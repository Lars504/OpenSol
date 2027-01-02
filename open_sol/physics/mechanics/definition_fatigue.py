"""The fatigue features of the solids: cycle_fatigue (life from the inelastic strain or work of the last cycle,
nonlinear solids), stress_fatigue (Miner damage of the stress history or of a repeated static load at every stress
point) and history_fatigue (the same laws on a recorded probe history): params, validation, build and estimates; the
runtime is fatigue.py, the laws fatigue_laws.py."""
import numpy as np

from ...core import time_estimate as te
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...model.definition_helpers import element_order, is_axisymmetric, study_duration
from ...model.schema import (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path,
                             refusal_issue)
from .definition_common import background_context, plain_value, solid_study
from .constitutive import ANNEALING
from .definition_material_laws import constant_stiffness, linear_elastic_only, used_laws
from .definition_safety import _selected_solids, solver_name
from .fatigue import (ACCUMULATED, AVERAGE, FATIGUE_FIELDS, LOCAL, SHOWN_LOG_LIFE, SIGNED_MAX_PRINCIPAL,
                      SIGNED_MEASURES, SIGNED_VON_MISES, STRAIN_QUANTITY, STRAIN_RANGE, STRAIN_UNIT, STRESS_UNIT,
                      WORK_QUANTITY, CycleFatigue, StressFatigue, history_table, host_members,
                      report_warnings)
from .fatigue_laws import (STACK_DEPTH, STRAIN_MEAN_RULES, STRESS_MEAN_RULES, CoffinManson, Darveaux, MorrowEnergy,
                           StrainLife, StressLife)
from .stress_measures import stress_components

CYCLE_FATIGUE, STRESS_FATIGUE, HISTORY_FATIGUE = 'cycle_fatigue', 'stress_fatigue', 'history_fatigue'
STRESS_STUDIES = (STATIONARY_STUDY, TIME_DEPENDENT_STUDY)
_NONLINEAR_TYPES = ('nonlinear_solid', 'nonlinear_solid_3d')
_CONTACT_TYPES = ('rigid_contact', 'contact_pair', 'self_contact')
_ACCUMULATED_FIELDS = ('equivalent_plastic_strain', 'equivalent_creep_strain', STRAIN_QUANTITY, WORK_QUANTITY)
_UNSIGNED_FIELDS = ('von_mises', 'max_shear_stress')
_STEPS_PER_CYCLE = 10    # time steps per cycle below which cycle_fatigue warns (guess)
_CYCLE_ARRAYS = 6        # float64 per element of a local cycle_fatigue: last sample, cycle ends, volumes, indices
_POINT_ARRAYS = STACK_DEPTH + 12   # float64 / int64 per stress point of a StressFatigue (stack, damage, peak cycle ...)
_COUNT_PASSES = 60       # float64 passes per stress point and time step: scalar stress, stack reads and writes (guess)
_COUNT_CALLS = 150       # numpy calls per step (guess)

_COFFIN_MANSON, _MORROW_ENERGY, _DARVEAUX = 'coffin_manson', 'morrow_energy', 'darveaux'
_STRESS_LIFE, _STRAIN_LIFE = 'stress_life', 'strain_life'
# life model -> (law, {law field: Param}, the quantity it reads)
_CYCLE_LAWS = {
    _COFFIN_MANSON: (CoffinManson, ('fatigue_ductility_coefficient', 'fatigue_ductility_exponent'), STRAIN_QUANTITY),
    _MORROW_ENERGY: (MorrowEnergy, ('energy_coefficient', 'energy_exponent'), WORK_QUANTITY),
    _DARVEAUX: (Darveaux, ('k1', 'k2', 'k3', 'k4', 'reference_energy', 'crack_length'), WORK_QUANTITY)}


# ---- params ----
def _constant(name, label, unit, visible_if, help_text, tip, positive=True) -> Param:
    """A law constant without a default: the model must state it (_law refuses a missing one)."""
    bounds = {'min': 0.0, 'min_exclusive': True} if positive else {}
    return Param(name, 'float', None, label=label, unit=unit, optional=True, visible_if=visible_if,
                 help=help_text + ' Required: no default.', tip=tip, **bounds)


def _ductility_params(visible_if) -> tuple:
    return (
        _constant('fatigue_ductility_coefficient', "Fatigue ductility coefficient", '1', visible_if,
                  "eps_f' > 0 of the plastic part eps_f' (2N)^c (N cycles, 2N reversals, strain amplitude).",
                  'From a fit of strain amplitude against the number of load reversals (two per cycle). Fits against '
                  'cycles or strain range have other numbers: convert them.'),
        _constant('fatigue_ductility_exponent', 'Fatigue ductility exponent', '1', visible_if,
                  "c < 0 of eps_f' (2N)^c, typed with its sign (metals -0.5 to -0.7).",
                  'Slope of the plastic part of the life curve. Type it as a negative number.', positive=False))


def _strength_params(visible_if, exponent_text) -> tuple:
    return (
        _constant('fatigue_strength_coefficient', 'Fatigue strength coefficient', 'Pa', visible_if,
                  "sigma_f' > 0 of the stress amplitude sigma_f' (2N)^b at zero mean stress (N cycles, 2N reversals).",
                  'Stress amplitude the life curve gives at a single load reversal. From a fit against cycles, '
                  'multiply its coefficient by 2 to the power of minus the exponent.'),
        _constant('fatigue_strength_exponent', 'Fatigue strength exponent', '1', visible_if,
                  f"b < 0 of sigma_f' (2N)^b, typed with its sign (metals -0.05 to -0.12){exponent_text}.",
                  'Slope of the stress-life line in a doubly logarithmic plot. Type it as a negative number.',
                  positive=False))


def _ultimate_param(visible_if) -> Param:
    return _constant('ultimate_strength', 'Ultimate tensile strength', 'Pa', visible_if,
                     'S_u > 0 of the goodman and gerber mean-stress rules.',
                     'Stress at which the material tears in a tensile test.')


def _endurance_param(visible_if) -> Param:
    return Param('endurance_limit', 'float', 0.0, label='Endurance limit', unit='Pa', min=0.0, visible_if=visible_if,
                 help='Fully reversed amplitude (after the mean-stress rule) up to which a cycle does no damage; 0 = '
                      'none. In a history with larger cycles small ones do count: leave 0 for variable amplitude.',
                 tip='Stress amplitude the material carries for ever. Leave it at 0 for loads of changing size, for '
                     'solders and for most aluminium alloys, which have no such limit.')


_STRESS_MEAN_LABELS = (('none', 'Ignored'), ('goodman', 'Goodman (straight line, cautious)'),
                       ('gerber', 'Gerber (parabola, ductile metals)'), ('morrow', 'Morrow'),
                       ('swt', 'Smith-Watson-Topper'))
_STRESS_MEAN_HELP = ("Fully reversed amplitude s_ar of the same life from amplitude s_a and mean s_m: none s_a; "
                     "goodman s_a / (1 - s_m / S_u); gerber s_a / (1 - (s_m / S_u)^2); morrow "
                     "s_a / (1 - s_m / sigma_f'); swt "
                     'sqrt((s_a + s_m) s_a). A compressive mean is taken as 0 (swt: it helps; no tension, no damage).')
_CRITICAL_DAMAGE = Param(
    'critical_damage', 'float', 1.0, label='Damage at failure', unit='1', min=0.0, min_exclusive=True,
    help='Miner sum D at failure: life = critical_damage / D repeats. 1 = the plain Palmgren-Miner rule.',
    tip='One is the usual rule. Tests with loads of changing size often fail earlier, so design codes take a smaller '
        'value.')
_START_TIME = Param(
    'start_time', 'float', 0.0, label='Count from', unit='s', min=0.0,
    help='time_dependent: samples before this time [s] are left out (a transient that happens once). The history from '
         'here to the end of the run is one repeat; it should end where it starts, else the closing change is missed.',
    tip='Leave out a start-up phase that does not repeat in service.')


def _shown(name, *choices):
    return ((name, choices),)


_LIFE_MODEL = Param(
    'life_model', 'choice', _COFFIN_MANSON, label='Life model', choices=tuple(_CYCLE_LAWS),
    choice_labels=((_COFFIN_MANSON, 'Coffin-Manson (inelastic strain)'), (_MORROW_ENERGY, 'Morrow (inelastic work)'),
                   (_DARVEAUX, 'Darveaux (crack start and growth)')),
    help="coffin_manson: d_eps_in / 2 = eps_f' (2N)^c of the inelastic strain per cycle; morrow_energy: dW = W0 N^c of "
         'the inelastic work density per cycle; darveaux: N = K1 (dW/W_ref)^K2 + a / (K3 (dW/W_ref)^K4), dW averaged '
         'over the selection.',
    tip='Which measured life curve you have.\n\n- Coffin-Manson: life against plastic or creep strain per cycle\n'
        '- Morrow: life against energy lost per cycle\n- Darveaux: solder joints, cycles until a crack starts plus '
        'its growth through the joint')
_STRAIN_MEASURE = Param(
    'strain_measure', 'choice', STRAIN_RANGE, label='Strain per cycle', choices=(STRAIN_RANGE, ACCUMULATED),
    choice_labels=((STRAIN_RANGE, 'Range (half the accumulated strain)'), (ACCUMULATED, 'Accumulated strain')),
    visible_if=_shown('life_model', _COFFIN_MANSON),
    help='range: d_eps_in = half the equivalent inelastic strain accumulated in the cycle (exact for a loop that goes '
         'forth and back along one direction, an upper bound of the range otherwise). accumulated: that whole strain '
         "in place of d_eps_in, for laws fitted to it: N = C / eps_acc is eps_f' = C, c = -1.",
    tip='Use what the life curve was fitted to. A strain that goes up and back down counts twice in the accumulated '
        'strain and once in the range.')
_EVALUATION = Param(
    'evaluation', 'choice', AVERAGE, label='Evaluate', choices=(AVERAGE, LOCAL),
    choice_labels=((AVERAGE, 'Volume average of the selection'), (LOCAL, 'Every element')),
    visible_if=_shown('life_model', _COFFIN_MANSON, _MORROW_ENERGY),
    help='average: one life from the volume mean over the selected domains (select a thin layer at the interface). '
         'local: a life per element (its mean over the integration points), the table gives the shortest; at a corner '
         'or an edge between materials it falls without limit as the mesh is refined. darveaux always averages.',
    tip='The average over a thin layer changes little with the mesh. The value of every element shows where failure '
        'starts, but at sharp corners it depends on the mesh.')
_ENERGY = _shown('life_model', _MORROW_ENERGY)
_CRACK = _shown('life_model', _DARVEAUX)
_CYCLE_PARAMS = (
    _LIFE_MODEL,
    *_ductility_params(_shown('life_model', _COFFIN_MANSON)),
    _STRAIN_MEASURE,
    _constant('energy_coefficient', 'Energy coefficient', 'J/m^3', _ENERGY,
              'W0 > 0 of dW = W0 N^c: the work density per cycle that fails in one cycle (1 MPa = 1e6 J/m^3).',
              'Energy per volume that would break the material in one cycle, from the fit of the life curve.'),
    _constant('energy_exponent', 'Energy exponent', '1', _ENERGY,
              'c < 0 of dW = W0 N^c, typed with its sign (N = (dW / W0)^(1/c)).',
              'Slope of the energy-life line. Type it as a negative number.', positive=False),
    _constant('k1', 'Crack start: cycles K1', '1', _CRACK,
              'K1 > 0 of N0 = K1 (dW / W_ref)^K2: cycles to a crack at dW = W_ref.',
              'Cycles until a crack starts when the energy per cycle equals the reference.'),
    _constant('k2', 'Crack start: exponent K2', '1', _CRACK, 'K2 < 0 of N0 = K1 (dW / W_ref)^K2.',
              'Exponent of the crack start law. A negative number.', positive=False),
    _constant('k3', 'Crack growth: rate K3', 'm', _CRACK,
              'K3 > 0 [m per cycle] of da/dN = K3 (dW / W_ref)^K4: growth at dW = W_ref. Published in inch per cycle: '
              'x 0.0254.',
              'Crack growth per cycle, in metres, when the energy per cycle equals the reference. Multiply a value in '
              'inches by 0.0254.'),
    _constant('k4', 'Crack growth: exponent K4', '1', _CRACK, 'K4 > 0 of da/dN = K3 (dW / W_ref)^K4.',
              'Exponent of the crack growth law, close to 1.'),
    _constant('reference_energy', 'Reference energy', 'J/m^3', _CRACK,
              'W_ref: the unit of dW in which K1 and K3 were fitted: 6894.757 for psi, 1e6 for MPa.',
              'The energy unit of the published constants: 6894.757 when they were given in psi, 1e6 for MPa. A wrong '
              'one changes the life by orders of magnitude.'),
    _constant('crack_length', 'Crack length at failure', 'm', _CRACK,
              'a > 0: length the crack grows until the joint fails, usually its diameter at the interface.',
              'How far the crack has to run, usually the width of the joint.'),
    _EVALUATION,
    Param('cycle_period', 'float', None, label='Cycle period', unit='s', optional=True, min=0.0, min_exclusive=True,
          help='Length of one load cycle [s]: cycles end at cycle_start + k cycle_period. Required: no default.',
          tip='How long one load cycle lasts.'),
    Param('cycle_start', 'float', 0.0, label='First cycle starts', unit='s', min=0.0,
          help='Start of the first counted cycle [s] (a warm-up or the reflow cooling before it is left out).',
          tip='Time at which the repeated load begins.'),
    Param('stabilisation_tolerance', 'float', 0.05, label='Settled within', unit='1', min=0.0, min_exclusive=True,
          help='Relative difference of the change per cycle between the last two cycles above which the result warns '
               'that the response has not stabilised.',
          tip='The life uses the last cycle, so consecutive cycles should be alike. A larger difference than this '
              'gives a warning.'))
_VALIDITY = (
    'A life law belongs to its fit: material, temperature, frequency, failure criterion. Energy and strain constants '
    'of solders, above all the darveaux K1 .. K4, were fitted to finite element results with one constitutive law, '
    'one element thickness at the interface and one averaging volume; with another creep / plasticity law, layer '
    'thickness or mesh they are not valid, and lives differ by factors. Even within the fit expect a factor of about '
    '2. ')


def _stress_params(dimensions) -> tuple:
    components = stress_components(dimensions)
    return (
        Param('stress_measure', 'choice', SIGNED_VON_MISES, label='Counted stress',
              choices=(*SIGNED_MEASURES, *components),
              choice_labels=((SIGNED_VON_MISES, 'von Mises with the sign of the mean stress'),
                             (SIGNED_MAX_PRINCIPAL, 'Largest principal stress (with sign)'),
                             *((name, f'Stress {name.rpartition("_")[2]}') for name in components)),
              help='Scalar whose cycles are counted: signed_von_mises = sign(s_xx + s_yy + s_zz) sqrt(3 J2); '
                   'signed_max_principal = the principal stress of the largest magnitude; or one stress component. '
                   'Valid for proportional stresses (fixed principal directions). Near pure shear the two signs are '
                   'undefined (the table warns): count the shear component, with constants for shear.',
              tip='Ductile metals: von Mises. Brittle or welded parts: principal stress. Shafts in torsion and other '
                  'parts in shear: the shear stress component.'),
        *_strength_params((), ''),
        Param('mean_stress', 'choice', 'none', label='Mean stress', choices=STRESS_MEAN_RULES,
              choice_labels=_STRESS_MEAN_LABELS, help=_STRESS_MEAN_HELP,
              tip='How a constant tension under the alternating stress shortens the life.'),
        _ultimate_param(_shown('mean_stress', 'goodman', 'gerber')),
        _endurance_param(()),
        Param('load_ratio', 'float', 0.0, label='Load ratio', unit='1', max=1.0,
              help='stationary study only: R = smallest / largest load. The solved stress S alternates between S and R '
                   'S: amplitude |S| (1 - R) / 2, mean S (1 + R) / 2; 0 = on and off, -1 = fully reversed. Every load '
                   '(thermal and initial stress too) scales with it.',
              tip='For a static solution: 0 when the load goes on and off, -1 when it reverses fully. Not used in a '
                  'time-dependent study, which counts the computed history.'),
        _START_TIME, _CRITICAL_DAMAGE)


_BY_STRESS, _BY_STRAIN = _shown('law', _STRESS_LIFE), _shown('law', _STRAIN_LIFE)
_HISTORY_PARAMS = (
    Param('source', 'str', '', label='Recorded history',
          help='Name of a time-series feature of this physics (solid_probe, solid_average): a stress [Pa] for '
               'stress_life, a strain for strain_life.',
          tip='Name of the probe whose record is evaluated.'),
    Param('law', 'choice', _STRESS_LIFE, label='Life curve', choices=(_STRESS_LIFE, _STRAIN_LIFE),
          choice_labels=((_STRESS_LIFE, 'Stress life (many cycles)'), (_STRAIN_LIFE, 'Strain life (few or many)')),
          help="stress_life: s_ar = sigma_f' (2N)^b. strain_life: eps_a = sigma_f'/E (2N)^b + eps_f' (2N)^c.",
          tip='Stress life for elastic loading, strain life when the material yields locally.'),
    *_strength_params((), ''),
    Param('mean_stress', 'choice', 'none', label='Mean stress', choices=STRESS_MEAN_RULES, visible_if=_BY_STRESS,
          choice_labels=_STRESS_MEAN_LABELS, help=_STRESS_MEAN_HELP,
          tip='How a constant tension under the alternating stress shortens the life.'),
    _ultimate_param(_BY_STRESS),
    _endurance_param(_BY_STRESS),
    *_ductility_params(_BY_STRAIN),
    _constant('youngs_modulus', "Young's modulus", 'Pa', _BY_STRAIN, 'E > 0 of the elastic part.',
              'Stiffness of the material the life curve was measured on.'),
    Param('strain_mean_stress', 'choice', 'none', label='Mean stress (strain life)', choices=STRAIN_MEAN_RULES,
          visible_if=_BY_STRAIN,
          choice_labels=(('none', 'Ignored'), ('morrow', 'Morrow'), ('swt', 'Smith-Watson-Topper')),
          help="morrow: (sigma_f' - s_m) in place of sigma_f'; swt: s_max eps_a = sigma_f'^2/E (2N)^2b + sigma_f' "
               "eps_f' (2N)^(b+c); both read the stress at the two turning points of every cycle from stress_source.",
          tip='How a constant tension shortens the life. Needs the stress at the same point.'),
    Param('stress_source', 'str', '', label='Stress history', visible_if=_shown('strain_mean_stress', 'morrow', 'swt'),
          help='Time-series feature with the stress [Pa] along the strain, at the same point.',
          tip='Name of the probe with the stress at the same place and in the same direction.'),
    _START_TIME, _CRITICAL_DAMAGE)


# ---- laws ----
def _law(law_type, names, values, **more):
    """The law from the feature values `names`; ValueError naming what is missing or out of range."""
    missing = [name for name in names if values.get(name) is None]
    if missing:
        raise ValueError(f"set {', '.join(missing)} (from a source that states material, temperature and units; there "
                         'is no default)')
    return law_type(**{name: float(values[name]) for name in names}, **more)


def _cycle_law(values) -> tuple:
    """(law, quantity, evaluation) of a cycle_fatigue feature."""
    law_type, names, quantity = _CYCLE_LAWS[values['life_model']]
    if values.get('cycle_period') is None:
        raise ValueError('set cycle_period, the length of one load cycle [s]')
    return _law(law_type, names, values), quantity, AVERAGE if law_type is Darveaux else values['evaluation']


def _stress_law(values) -> StressLife:
    rule = values['mean_stress']
    names = ('fatigue_strength_coefficient', 'fatigue_strength_exponent',
             *(('ultimate_strength',) if rule in ('goodman', 'gerber') else ()), 'endurance_limit')
    return _law(StressLife, names, values, mean_stress=rule)


def _history_law(values):
    if values['law'] == _STRESS_LIFE:
        return _stress_law(values)
    return _law(StrainLife, ('fatigue_strength_coefficient', 'fatigue_strength_exponent',
                             'fatigue_ductility_coefficient', 'fatigue_ductility_exponent', 'youngs_modulus'), values,
                mean_stress=values['strain_mean_stress'])


# ---- build and results ----
def _attach(solver, check):
    solver.fatigue_checks = (*getattr(solver, 'fatigue_checks', ()), check)
    return check


def _apply_cycle(ctx, solver, feature_spec, values, selection):
    study = solid_study(ctx.spec, solver_name(ctx, feature_spec))
    if study != TIME_DEPENDENT_STUDY:
        raise ValueError(f"cycle fatigue '{feature_spec.name}': {_cycle_study_text(study)}")
    law, quantity, evaluation = _cycle_law(values)
    return _attach(solver, CycleFatigue(
        feature_spec.name, law, quantity, host_members(ctx.domain_mask(selection.entities)), evaluation,
        float(values['cycle_period']), float(values['cycle_start']), float(values['stabilisation_tolerance']),
        values['strain_measure']))


def _apply_stress(ctx, solver, feature_spec, values, selection):
    physics_spec = ctx.spec.physics_by_name(solver_name(ctx, feature_spec))
    study = solid_study(ctx.spec, physics_spec.name)
    if study not in STRESS_STUDIES:
        raise ValueError(f"stress fatigue '{feature_spec.name}': {_stress_study_text(study)}")
    stationary = study == STATIONARY_STUDY
    problem = _not_proportional(physics_spec) if stationary else ''
    if problem:
        from .plate_shell_dynamics import validated_check   # lazy: definitions load no solver code at import
        validated_check(ctx.domain).refuse(f"stress fatigue '{feature_spec.name}': {problem}", _RATIO_CONSEQUENCE)
    return _attach(solver, StressFatigue(
        feature_spec.name, _stress_law(values), values['stress_measure'],
        host_members(ctx.domain_mask(selection.entities)),
        load_ratio=float(values['load_ratio']) if stationary else None,
        start_time=float(values['start_time']), critical_damage=float(values['critical_damage']),
        at_rest=physics_spec.type in _NONLINEAR_TYPES))


def _apply_history(ctx, solver, feature_spec, values, selection):
    return dict(values), _history_law(values)


def _check_result(session, solver, check, feature_spec, options):
    return report_warnings(solver.domain, feature_spec.name, check.result(solver))


def _history_result(session, solver, built, feature_spec, options):
    values, law = built
    physics = next(physics.name for physics in session.spec.physics
                   if any(feature is feature_spec for feature in physics.features))

    def series(source, unit) -> dict:
        record = session.feature_result(physics, source)
        if record.get('kind') != 'timeseries' or record.get('unit') != unit:
            raise ValueError(f"history fatigue '{feature_spec.name}': '{source}' gives {record.get('component')!r} "
                             f"[{record.get('unit')}], needed is a time series in {unit}")
        return record

    record = series(values['source'].strip(), STRESS_UNIT if values['law'] == _STRESS_LIFE else STRAIN_UNIT)
    stresses = None
    if _needs_stress(values):
        stress_record = series(values['stress_source'].strip(), STRESS_UNIT)
        if not np.array_equal(np.asarray(stress_record['t']), np.asarray(record['t'])):
            raise ValueError(f"history fatigue '{feature_spec.name}': '{values['source']}' and "
                             f"'{values['stress_source']}' were not recorded at the same times")
        stresses = stress_record['values']
    return report_warnings(solver.domain, feature_spec.name, history_table(
        record['t'], record['values'], law, stresses, float(values['start_time']), float(values['critical_damage'])))


def _needs_stress(values) -> bool:
    return values['law'] == _STRAIN_LIFE and values['strain_mean_stress'] != 'none'


# ---- validation ----
_RATIO_CONSEQUENCE = ('the stress at the solved load is scaled by the load ratio although this solid does not respond '
                      'in proportion to its load: amplitude and mean stress are wrong by an unknown amount')


def _cycle_study_text(study) -> str:
    return f'needs the {TIME_DEPENDENT_STUDY} study that runs at least one load cycle, not a {study} one'


def _stress_study_text(study) -> str:
    return (f'not available in a {study} study (a mode shape has an arbitrary amplitude, a frequency response a '
            f'complex one): use a {STATIONARY_STUDY} study with a load_ratio or a {TIME_DEPENDENT_STUDY} one')


def _not_proportional(physics_spec) -> str:
    """Why the static stress of the physics does not scale with its loads ('' when it does)."""
    settings = physics_spec.settings
    if settings.get('geometric_nonlinearity') is True:
        return ('with geometric_nonlinearity the stress does not scale with the load, so the state at the other end of '
                f'the cycle is unknown; run the cycle in a {TIME_DEPENDENT_STUDY} study')
    if physics_spec.type not in _NONLINEAR_TYPES:
        return ''
    if not constant_stiffness(physics_spec, settings):
        return ('with a nonlinear material law or a stiffness that follows the temperature the stress does not scale '
                'with the load, so the state at the other end of the cycle is unknown; '
                f'run the cycle in a {TIME_DEPENDENT_STUDY} study')
    if any(feature.enabled and feature.type in _CONTACT_TYPES for feature in physics_spec.features):
        return ('with contact the stress does not scale with the load, so the state at the other end of the cycle is '
                f'unknown; run the cycle in a {TIME_DEPENDENT_STUDY} study')
    return ''


def _selection_issues(vctx, path, name, entities, what) -> list:
    solids = _selected_solids(vctx, entities)
    if not solids:
        return [Issue('error', path, f'{name}: no selected object has a material with a stiffness')]
    if len(solids) > 1:
        return [Issue('warning', path, f"{name}: one set of life constants{what} is used for {len(solids)} materials "
                                       f"({', '.join(solid.name for solid in solids)}): select one material, or add "
                                       'one feature per material')]
    return []


def _validate_cycle(vctx, physics_spec, feature_spec, values):
    vctx, path = background_context(vctx, physics_spec), feature_path(physics_spec, feature_spec)
    if vctx.study_type != TIME_DEPENDENT_STUDY:
        return [Issue('error', path, f'{CYCLE_FATIGUE}: {_cycle_study_text(vctx.study_type)}')]
    try:
        _, _, evaluation = _cycle_law(values)
    except ValueError as exc:
        return [Issue('error', path, f'{CYCLE_FATIGUE}: {exc}')]
    issues = _selection_issues(vctx, path, CYCLE_FATIGUE, feature_spec.selection,
                               ' and one average' if evaluation == AVERAGE else '')
    if linear_elastic_only(physics_spec, physics_spec.settings):
        issues.append(Issue('error', path, f'{CYCLE_FATIGUE}: every material law of this solid is linear_elastic, so '
                                           'no cycle leaves inelastic strain or work; choose a plastic or creep law, '
                                           f'or {STRESS_FATIGUE}'))
    if values['life_model'] == _COFFIN_MANSON and any(
            law.get(ANNEALING) not in (None, '') for _, law, _ in used_laws(physics_spec, physics_spec.settings)):
        issues.append(Issue('warning', path, f'{CYCLE_FATIGUE}: the accumulated strain starts again at 0 where the '
                                             f'metal passes its {ANNEALING}; the last cycle must begin after that'))
    period, start = float(values['cycle_period']), float(values['cycle_start'])
    duration = study_duration(vctx)
    if isinstance(duration, (int, float)):
        cycles = (float(duration) - start) / period
        if cycles < 1.0 - 1e-9:
            issues.append(Issue('error', path, f'{CYCLE_FATIGUE}: the study ends at {float(duration):g} s, before the '
                                               f'first cycle is complete ({start + period:g} s)'))
        elif cycles < 2.0 - 1e-9:
            issues.append(Issue('warning', path, f'{CYCLE_FATIGUE}: only one complete cycle is solved, so nothing '
                                                 'shows whether the response has settled; solve three or more'))
    step = plain_value(physics_spec.settings.get('time_step'), vctx.parameters)
    if step is not None and step * _STEPS_PER_CYCLE > period * (1.0 + 1e-9):
        issues.append(Issue('warning', path, f'{CYCLE_FATIGUE}: time_step {step:g} s gives fewer than '
                                             f'{_STEPS_PER_CYCLE} steps per cycle of {period:g} s: the inelastic '
                                             'strain and work of a cycle are coarse'))
    if values['life_model'] == _DARVEAUX:
        issues.append(Issue('info', path, 'darveaux constants hold only for the constitutive law, the element '
                                          'thickness and the averaged layer they were fitted with'))
    return issues


def _validate_stress(vctx, physics_spec, feature_spec, values):
    vctx, path = background_context(vctx, physics_spec), feature_path(physics_spec, feature_spec)
    if vctx.study_type not in STRESS_STUDIES:
        return [Issue('error', path, f'{STRESS_FATIGUE}: {_stress_study_text(vctx.study_type)}')]
    try:
        _stress_law(values)
    except ValueError as exc:
        return [Issue('error', path, f'{STRESS_FATIGUE}: {exc}')]
    issues = _selection_issues(vctx, path, STRESS_FATIGUE, feature_spec.selection, '')
    if vctx.study_type == STATIONARY_STUDY:
        problem = _not_proportional(physics_spec)
        if problem:
            issues.append(refusal_issue(vctx.spec, path, f'{STRESS_FATIGUE}: {problem}', _RATIO_CONSEQUENCE))
        if float(values['load_ratio']) == 1.0:
            issues.append(Issue('warning', path, f'{STRESS_FATIGUE}: load_ratio 1 is a constant load without cycles'))
        return issues
    duration, start = study_duration(vctx), float(values['start_time'])
    if isinstance(duration, (int, float)) and start >= float(duration):
        issues.append(Issue('error', path, f'{STRESS_FATIGUE}: start_time {start:g} s is not before the end of the '
                                           f'study ({float(duration):g} s)'))
    return issues


def _validate_history(vctx, physics_spec, feature_spec, values):
    vctx, path = background_context(vctx, physics_spec), feature_path(physics_spec, feature_spec)
    if vctx.study_type != TIME_DEPENDENT_STUDY:
        return [Issue('error', path, f'{HISTORY_FATIGUE} needs a {TIME_DEPENDENT_STUDY} study: a {vctx.study_type} one '
                                     'records no history')]
    try:
        _history_law(values)
    except ValueError as exc:
        return [Issue('error', path, f'{HISTORY_FATIGUE}: {exc}')]
    physics_type = vctx.registry.physics_type(physics_spec.type)
    recorders = {feature.name: feature for feature in physics_spec.features if feature.enabled
                 and physics_type.feature_type(feature.type).result_kind == 'timeseries'}
    issues = []
    for param in ('source', *(('stress_source',) if _needs_stress(values) else ())):
        name = values[param].strip()
        source = recorders.get(name)
        if source is None:
            issues.append(Issue('error', path, f"{HISTORY_FATIGUE}: {param} '{name}' is no enabled time-series feature "
                                               f"of '{physics_spec.name}' ({', '.join(recorders) or 'it has none'})"))
            continue
        component = source.params.get('component')
        if component in _ACCUMULATED_FIELDS:
            issues.append(Issue('error', path, f"{HISTORY_FATIGUE}: '{name}' records {component}, which only grows and "
                                               f'so has no cycles to count; use {CYCLE_FATIGUE}'))
        elif component in _UNSIGNED_FIELDS:
            issues.append(Issue('warning', path, f"{HISTORY_FATIGUE}: '{name}' records {component}, which is never "
                                                 'negative: a load that changes sign shows half its range and twice '
                                                 f'its cycles; record a stress component, or use {STRESS_FATIGUE}'))
    return issues


def fatigue_issues(vctx, physics_spec, shear_reason='') -> list:
    """Errors for a stored fatigue field without a feature that computes it per element, and for a stress_fatigue
    feature of a solid whose stress outputs miss the out-of-plane shears (shear_reason names it)."""
    stored = set(vctx.spec.study.stored_fields or [])
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    local = any(feature.type == STRESS_FATIGUE or (feature.type == CYCLE_FATIGUE
                                                   and feature.params.get('evaluation') == LOCAL
                                                   and feature.params.get('life_model') != _DARVEAUX)
                for feature in enabled)
    path = ('physics', physics_spec.name)
    issues = [Issue('error', path, f"stored field '{physics_spec.name}.{name}' needs an enabled {STRESS_FATIGUE} "
                                   f"feature (or a {CYCLE_FATIGUE} with evaluation '{LOCAL}')")
              for name in FATIGUE_FIELDS if f'{physics_spec.name}.{name}' in stored and not local]
    if shear_reason:
        issues += [Issue('error', feature_path(physics_spec, feature), f'{STRESS_FATIGUE} is not available with '
                         f'{shear_reason}: the stress outputs do not hold its out-of-plane shears')
                   for feature in enabled if feature.type == STRESS_FATIGUE]
    return issues


# ---- estimates ----
def _points_per_element(settings_values, dimensions, nonlinear) -> int:
    """Stress samples per element: integration points (nonlinear solids), else the P1 / P2 dof points."""
    order = element_order(settings_values)
    if not nonlinear:
        return {(2, 1): 3, (2, 2): 6, (3, 1): 4, (3, 2): 10}[dimensions, order]
    if dimensions == 3:
        return 1 if order == 1 else 4
    return 12 if is_axisymmetric(settings_values) else (3 if order == 1 else 6)


def _cycle_memory(values, n_selected_cells, mesh, context):
    if values.get('evaluation') != LOCAL or values.get('life_model') == _DARVEAUX:
        return MemoryEstimate.from_items(host_items=())
    return MemoryEstimate.from_items(host_items=(('cycle ends of the inelastic strain or work per element (host)',
                                                  _CYCLE_ARRAYS * FLOAT64_BYTES * int(n_selected_cells)),))


def _stress_memory(dimensions):
    def memory_estimate(values, n_selected_cells, mesh, context):
        physics_spec = context.physics_spec
        settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
        points = int(n_selected_cells) * _points_per_element(settings, dimensions,
                                                             physics_spec.type in _NONLINEAR_TYPES)
        stresses = 3 * len(stress_components(dimensions)) * FLOAT64_BYTES * points
        items = [('stress samples of the fatigue points (host)', stresses)]
        if background_context(context, physics_spec).spec.study.type == TIME_DEPENDENT_STUDY:
            items.append((f'rainflow stacks ({STACK_DEPTH} turning points per stress point) and a copy for the result '
                          '(host; deeper for irregular histories)', 2 * _POINT_ARRAYS * FLOAT64_BYTES * points))
        return MemoryEstimate.from_items(host_items=tuple(items))
    return memory_estimate


def with_fatigue_time(estimate, kind, dimensions, nonlinear=False):
    """time_estimate of a solid type: `estimate` + the stress samples and the rainflow counting per time step of its
    enabled stress_fatigue features (mesh kind `kind`; the whole solid counted as selected, passes guessed)."""
    def time_estimate(settings_values, mesh, context):
        base = estimate(settings_values, mesh, context)
        features = sum(feature.enabled and feature.type == STRESS_FATIGUE for feature in context.physics_spec.features)
        study = background_context(context, context.physics_spec).study.type
        if not features or mesh.kind != kind or study != TIME_DEPENDENT_STUDY:
            return base
        points = float(mesh.n_elements) * _points_per_element(settings_values, dimensions, nonlinear)
        return te.combine((base, te.TimeEstimate((te.TimeItem(
            'fatigue: stress samples and rainflow counting', 'step', float(features), 'guess',
            (te.HostStream(_COUNT_PASSES * FLOAT64_BYTES * points), te.PythonCalls(_COUNT_CALLS)), per_step=True),))))
    return time_estimate


# ---- features ----
_FIELDS_TEXT = (f'Display fields {" and ".join(FATIGUE_FIELDS)} (per element, the most damaged point; 0 / '
                f'{SHOWN_LOG_LIFE:g} where nothing is damaged or selected) belong to the whole run up to now, also '
                'under an earlier snapshot. ')


def _cycle_feature(grid) -> FeatureType:
    return FeatureType(
        CYCLE_FATIGUE, 'Fatigue life per cycle', 'monitor', 'domain', result_kind='table', grids=(grid,),
        params=_CYCLE_PARAMS,
        summary='Predicts after how many cycles a part that yields or creeps in every load cycle fails, for example a '
                'solder joint.',
        description=('Low-cycle fatigue from the last complete cycle of a time_dependent run: the change of the '
                     'equivalent inelastic strain or of the inelastic work density per reference volume over that '
                     'cycle (linear between the time steps around each cycle end) in the chosen life law. Run enough '
                     'cycles for it to settle: the table compares it with the cycle before and warns above '
                     f"stabilisation_tolerance. {_VALIDITY}Result 'table' with one row (each column also an extra): "
                     'life [cycles] (darveaux: + initiation_life, growth_life), damage_per_cycle = 1 / life, '
                     'change_per_cycle, previous_change, relative_change, cycles_solved, averaged_volume (planar: per '
                     'm of depth) or, evaluation local, x, y (z) of the element with the shortest life; warnings. '
                     f'Evaluation local: {_FIELDS_TEXT}Published fits in other units: N against the strain range or '
                     'against cycles instead of reversals have other coefficients.'),
        apply=_apply_cycle, result=_check_result, validate=_validate_cycle, memory_estimate=_cycle_memory,
        memory_estimate_context=True)


def _stress_feature(grid, dimensions) -> FeatureType:
    return FeatureType(
        STRESS_FATIGUE, 'Fatigue damage from stress', 'monitor', 'domain', result_kind='table', grids=(grid,),
        params=_stress_params(dimensions),
        summary='Predicts from the stress how often a load can repeat before a part cracks, and shows where, for parts '
                'that stay elastic.',
        description=("High-cycle fatigue with the stress-life line s_ar = sigma_f' (2N)^b at every stress point of the "
                     'selected domains (nonlinear solids: integration points; others: the element values at its nodes, '
                     'not averaged). time_dependent: rainflow cycles of the computed history (ASTM E1049; what stays '
                     'open counts as half cycles), counted while it runs, and their Miner sum; life = number of '
                     'repeats of the whole history from start_time. The time step must resolve the stress peaks. '
                     'stationary: the solved state cycled with load_ratio; life in cycles; linear solids only. '
                     "Result 'table' with one row for the most damaged point (each column also an extra): life, "
                     'damage of one repeat, stress_amplitude and mean_stress of the most damaging cycle, '
                     'reversed_amplitude after the mean-stress rule, cycles_counted, time_to_failure '
                     f'(time_dependent), x, y (z) of its element; warnings. {_FIELDS_TEXT}Constants must be those of '
                     'the part: surface finish, size, notch, temperature and survival probability are not corrected '
                     'here. Re-entrant corners and clamped edges are singular in linear elasticity: the life there '
                     'falls with every refinement, so round them or leave them out of the selection. Not for '
                     'rotating principal directions (non-proportional loading) or crack growth.'),
        apply=_apply_stress, result=_check_result, validate=_validate_stress,
        memory_estimate=_stress_memory(dimensions), memory_estimate_context=True)


def _history_feature(grids) -> FeatureType:
    return FeatureType(
        HISTORY_FATIGUE, 'Fatigue life of a recorded history', 'monitor', None, result_kind='table', grids=grids,
        params=_HISTORY_PARAMS,
        summary='Counts the load cycles in the record of a stress or strain probe and predicts how often it can '
                'repeat.',
        description=('Rainflow count (ASTM E1049, open ranges as half cycles) and Miner sum of one recorded time '
                     "series of this physics with a stress-life or strain-life curve. Result 'table' with one row "
                     '(each column also an extra): life [repeats of the history], damage of one repeat, amplitude, '
                     'mean and mean_stress of the most damaging cycle, cycles_counted, time_to_failure [s]; extras per '
                     'cycle: '
                     'cycle_amplitude, cycle_mean, cycle_count (1 or 0.5), cycle_life; warnings. A probe sees one '
                     'point and one component: place it where the damage is largest. '
                     'The series starts with its first sample (nonlinear solids: the end of the first time step, not '
                     'the rest state).'),
        apply=_apply_history, result=_history_result, validate=_validate_history)


def fatigue_features(grid, dimensions, history_grids=None, nonlinear=False) -> tuple:
    """The fatigue FeatureTypes of a solid type: on its triangle / tetrahedron mesh kind `grid`, history_fatigue on
    history_grids (default: grid); cycle_fatigue for the nonlinear solids only."""
    return (*((_cycle_feature(grid),) if nonlinear else ()), _stress_feature(grid, dimensions),
            _history_feature(tuple(history_grids or (grid,))))
