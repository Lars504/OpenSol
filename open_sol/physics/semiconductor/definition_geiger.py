"""Model-layer feature geiger_mode of drift_diffusion (geiger.py: avalanche trigger probabilities, dark counts, detected
light, ionisation integral and breakdown voltage), its validation, scalar outputs and estimates; imported by
definition.py."""
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, solver_items
from ...core.solve_method import MethodStep
from ...model.expressions import is_identifier
from ...model.schema import FeatureType, Issue, Param, feature_path, refusal_issue
from ...solvers.direct_estimates import factor_device_bytes, operator_copy_bytes
from .definition_circuit import driven_terminals
from .definition_field_generation import IMPACT_FEATURE, given_coefficients
from .definition_transient import steps_in_time
from .geiger import ORIGINS, SCHOTTKY_CONSEQUENCE
from .solver import GEIGER_SCALARS

GEIGER_FEATURE_TYPE = 'geiger_mode'
GEIGER_PART = 'avalanche probabilities'   # label of its run-time items
_TERMINAL_FEATURES = ('ohmic_contact', 'gate', 'schottky_contact')
_REFUSED = {'impact_ionization': 'above breakdown it leaves no steady state; geiger_mode brings its own coefficients',
            'light_emission': 'its light would trigger avalanches too',
            'nonlocal_band_to_band_tunneling': 'its electrons and holes start at two different places',
            'hall_effect': 'a magnetic field turns the paths of the carriers'}
_NEWTON_GUESS = 10      # Newton steps of the probabilities from 1 (more just above breakdown)
_ARNOLDI_GUESS = 12     # solves of one ionisation integral on its factor
_SITE_ARRAYS = 90       # float64 per site: hop rates, gains, losses, the Newton blocks and the Arnoldi vectors


def _geiger_features(physics_spec) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == GEIGER_FEATURE_TYPE]


def has_geiger_mode(physics_spec) -> bool:
    """Whether a geiger_mode feature is enabled."""
    return bool(_geiger_features(physics_spec))


def _seeks_breakdown(physics_spec) -> bool:
    """Whether the feature names a terminal (the ionisation integral is then computed at every voltage step)."""
    return any((feature.params or {}).get('terminal') for feature in _geiger_features(physics_spec)
               if isinstance(feature.params, dict))


def geiger_scalar_names(physics_spec) -> list:
    """Scalar outputs of the geiger_mode feature (DriftDiffusionPhysics.scalars)."""
    return [f'{prefix}{feature.name}' for feature in _geiger_features(physics_spec)[:1] if is_identifier(feature.name)
            for prefix in GEIGER_SCALARS if prefix != 'breakdown_voltage_' or _seeks_breakdown(physics_spec)]


# ---- estimates ----
def geiger_iterations(physics_spec, ramp_steps) -> tuple:
    """(factorisations + solves on a kept factor, those solves) of one evaluation: an ionisation integral per voltage
    step with a terminal and at the end, then the Newton steps."""
    integrals = 1 + (ramp_steps if _seeks_breakdown(physics_spec) else 0)
    kept = integrals * (_ARNOLDI_GUESS - 1)
    return integrals + kept + _NEWTON_GUESS, kept


def geiger_memory(context, sites, csr_entries, cudss, host_factor_bytes) -> dict:
    """from_items groups of the probability system (2 unknowns per site) beside the Newton one and 'labels' of the
    solve method: its arrays, matrix and factor (host: host_factor_bytes; cuDSS: on the device)."""
    if not has_geiger_mode(context.physics_spec):
        return {'host_items': [], 'run_items': [], 'external_items': [], 'external_extra': 0, 'labels': []}
    host = [('avalanche probabilities: rates and vectors (float64)', _SITE_ARRAYS * FLOAT64_BYTES * int(sites)),
            ('avalanche probabilities: host matrix (float64)', 2 * FLOAT64_CSR_ENTRY_BYTES * int(csr_entries))]
    if not cudss:
        factor = ('avalanche probabilities: LU factor (heuristic, scaled from the Newton one)', int(host_factor_bytes))
        return {'host_items': host + [factor], 'run_items': [], 'external_items': [], 'external_extra': 0,
                'labels': [label for label, _ in host + [factor]]}
    permanent, extra = factor_device_bytes(2 * sites, csr_entries, FLOAT64_BYTES, 3 if context.spec.is_3d else 2,
                                           False, symmetric=False)
    copies, = solver_items('linear', (('cuDSS copies of the avalanche probability matrix',
                                       operator_copy_bytes(2 * sites, csr_entries, FLOAT64_BYTES, symmetric=False)),))
    factor, = solver_items('linear', (('cuDSS LU factor of the avalanche probabilities (outside the cupy pool)',
                                       permanent),))
    return {'host_items': host, 'run_items': [copies], 'external_items': [factor], 'external_extra': extra,
            'labels': [label for label, _ in host + [copies, factor]]}


def geiger_method_step(physics_spec, labels, work) -> MethodStep:
    """SolveMethod step of the evaluation after the solve; labels: its memory items, work: its run-time items."""
    ramp = (' At every voltage step the ionisation integral is computed too; the voltage where it reaches 1 is the '
            'breakdown voltage.' if _seeks_breakdown(physics_spec) else '')
    return MethodStep(
        'geiger', 'Find the chance that a carrier starts an avalanche',
        'On the finished solution (no avalanche in it) two linked equations give at every place the probability that '
        'one electron or one hole there starts an avalanche that lasts. A Newton iteration starts from certainty and '
        'falls to the solution. The dark counts are the pairs generated without light times this probability.' + ramp,
        role='linear', terms=('newton',), creates=tuple(labels), work=tuple(work),
        equation=(r'\sum_{j} h^{n}_{ij} \left( P_{n,j} - P_{n,i} \right) - r_{n,i} P_{n,i} + \sum_{j} g^{n}_{ij} '
                  r'\frac{Q_{i} + Q_{j}}{2} &= 0 \\ Q &= \left( 1 - P_{n} \right) S, \quad '
                  r'S = P_{n} + P_{p} - P_{n} P_{p} \\ '
                  r'R_{\text{dark}} &= \int G_{\text{thermal}} \, S \, dV'),
        symbols=(('P_{n}, P_{p}', 'chance that one electron / one hole starts a lasting avalanche (holes: the same '
                                  'equation with their rates)'),
                 ('S', 'the same for an electron-hole pair'),
                 ('Q', 'chance that a new pair starts it and the electron that made the pair does not'),
                 (r'h^{n}_{ij}', 'electrons that cross from cell i to its neighbour j per second and electron density'),
                 (r'g^{n}_{ij}', 'pairs an electron creates on that step, from the ionisation coefficient'),
                 (r'r_{n,i}', 'loss by recombination'),
                 (r'G_{\text{thermal}}', 'pairs generated without light, by traps, surfaces and tunnelling')))


# ---- feature ----
def _apply(ctx, solver, feature_spec, values, selection):
    return solver.set_geiger_mode(feature_spec.name, ctx.domain_mask(selection.entities), values['model'],
                                  given_coefficients(values), str(values['terminal'] or '') or None,
                                  values['photon_rate'])


def _result(session, solver, name, feature_spec, options):
    report = solver.geiger_report()
    rate = '1/s' if solver.current_unit == 'A' else '1/(s m)'
    units = {'ionization_integral': '1', 'trigger_probability': '1', 'dark_count_rate': rate,
             **{f'dark_{origin}': rate for origin in ORIGINS}, 'light_count_rate': rate,
             'detection_probability': '1', 'breakdown_voltage': 'V'}
    columns = [key for key in units if key in report]
    return {'kind': 'table', 'columns': ['feature'] + columns, 'units': [''] + [units[key] for key in columns],
            'rows': [[name] + [float(report[key]) for key in columns]], **{key: float(report[key]) for key in columns}}


def _validate(vctx, physics_spec, feature_spec, values):
    """One feature per physics, no term that contradicts the steady state without avalanche, no transient time steps,
    a terminal of the device whose voltage the ramp sets (the build raises the same)."""
    path, issues = feature_path(physics_spec, feature_spec), []

    def error(text):
        issues.append(Issue('error', path, text))

    others = [feature.name for feature in _geiger_features(physics_spec) if feature is not feature_spec]
    if others:
        error(f"one {GEIGER_FEATURE_TYPE} per physics (also {', '.join(others)}): select all domains in one feature")
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _REFUSED:
            error(f"disable {feature.type} '{feature.name}' beside {GEIGER_FEATURE_TYPE}: {_REFUSED[feature.type]}")
    if any(feature.enabled and feature.type == 'schottky_contact' for feature in physics_spec.features):
        issues.append(refusal_issue(vctx.spec, path, f'{GEIGER_FEATURE_TYPE} does not count the emission of a '
                                                     'schottky_contact', SCHOTTKY_CONSEQUENCE))
    if steps_in_time(physics_spec.settings if isinstance(physics_spec.settings, dict) else {}):   # in every study
        error(f"{GEIGER_FEATURE_TYPE} evaluates steady states: set time_stepping to 'quasi_static'")
    terminal = values.get('terminal') or ''
    if terminal:
        terminals = {feature.name for feature in physics_spec.features
                     if feature.enabled and feature.type in _TERMINAL_FEATURES}
        if terminal not in terminals:
            error(f"terminal '{terminal}' is no enabled ohmic_contact, schottky_contact or gate of "
                  f"{physics_spec.name}; terminals: {', '.join(sorted(terminals)) or 'none'}")
        if driven_terminals(physics_spec):
            error('no breakdown voltage with an external_circuit (the voltage ramp follows its sources): leave the '
                  'terminal empty')
    return issues


GEIGER_FEATURE = FeatureType(
    GEIGER_FEATURE_TYPE, 'Single-photon avalanche diode', 'domain_condition', 'domain', result_kind='table',
    params=(*IMPACT_FEATURE.params,
            Param('terminal', 'str', '', label='Terminal of the breakdown voltage',
                  help='ohmic_contact, schottky_contact or gate whose voltage at K = 1 is reported. '
                       'Every solve then ramps from zero voltage, all terminals in proportion, and evaluates K per '
                       'step (max_bias_step); empty: not sought.',
                  tip='Optional: contact whose voltage at breakdown you want to know. The solve then takes longer.'),
            Param('photon_rate', 'float', None, label='Arriving photons', unit='1/s', min=0.0, min_exclusive=True,
                  optional=True,
                  help='Photons per second on the whole device (planar 2D: per metre of depth, 1/(s m)): '
                       'detection_probability = detected counts / photon_rate. Empty: per absorbed photon (the '
                       'generated pairs outside the contacts).',
                  tip='Optional: number of photons that hit the device per second. Empty relates the detected '
                      'light to the absorbed photons only.')),
    summary='Single-photon detector biased above breakdown: the chance that a carrier starts an avalanche, the dark '
            'count rate, the share of photons detected and the breakdown voltage.',
    description='Bias the diode above breakdown without impact_ionization: the state then has the fields but no '
                'avalanche current (the armed detector); the ionisation coefficients here act on this evaluation '
                'alone. Result table (and scalars <column>_<feature>): ionization_integral K (pairs a pair creates '
                'directly, 1 = breakdown), trigger_probability (largest value of a pair), dark_count_rate = sum of '
                'dark_thermal (SRH, radiative, Auger), dark_surface (surface_recombination, interface_traps) and '
                'dark_tunneling (band-to-band and the trap-assisted excess), each the generation rate x the trigger '
                'probability of the pair; light_count_rate, the same for the generation features and coupled light; '
                'detection_probability; with a terminal breakdown_voltage (nan: not reached). Rates in 1/s, planar 2D '
                '1/(s m) per metre of depth; mirror planes count the whole device. Fields trigger_n, trigger_p, '
                'trigger_pair. Local ionisation model (no dead space) with drift, diffusion and recombination of the '
                'carriers, any mesh. Not included: afterpulsing, crosstalk, dead time, the quenching circuit, the '
                'timing jitter (mostly the build-up of the avalanche current) and dark counts of carriers that the '
                'contacts supply (the diffusion current of a doped layer thinner than its diffusion length; '
                'schottky_contact is refused for its emission). High-field cells: the ionisations per cell must stay '
                'well below 1.',
    apply=_apply, result=_result, validate=_validate, grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH))
