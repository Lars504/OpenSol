"""Qt-free rules of the study form both GUIs share (gui.settings_panel aliases them, web.forms_schema describes its study
form with them): the sweep, stored cut plane and mesh refinement Params and texts, the sweep preview, the refinement
switch-on blocker, the stored-field entries and the study edits (type, sweep, mesh refinement) as document.mutate
apply functions."""
from ..core.constants import TETRAHEDRON_MESH
from ..model.expressions import ExpressionError, error_message, evaluate_parameters, evaluate_scalar
from ..model.schema import Param, known_physics
from ..model.spec import AdaptationSpec, SweepSpec
from .form_text import display_number

SWEEP_RANGE_TIP = 'A number or an expression of other parameters, such as 500*nm or 1.3*a_lat.'
SWEEP_LOWER = Param('lower', 'float', None, label='Lower bound', help='First value of the range',
                    tip='First value of the swept parameter.\n\n' + SWEEP_RANGE_TIP
                        + ' May be larger than the upper bound (the sweep then runs downwards).')
SWEEP_UPPER = Param('upper', 'float', None, label='Upper bound', help='Last value of the range',
                    tip='Last value of the swept parameter.\n\n' + SWEEP_RANGE_TIP)
SWEEP_COUNT = Param('count', 'int', 5, label='Points', unit='1', min=1,
                    help='Number of values, both bounds included',
                    tip='Number of runs from the lower to the upper bound, both bounds included (1 = the lower bound '
                        'only).')
SWEEP_SPACING = Param('spacing', 'choice', 'linear', label='Spacing', choices=('linear', 'log', 'list'),
                      choice_labels=(('linear', 'Linear'), ('log', 'Logarithmic'), ('list', 'Custom values')),
                      help='Linear or logarithmic steps between the bounds, or the custom values below',
                      tip='Linear: equal steps between the bounds.\n'
                          'Logarithmic: equal ratios between the bounds (both non-zero, same sign).\n'
                          'Custom values: the list below, in its order; the bounds are not used.')
SWEEP_VALUES = Param('values', 'float_list', (), label='Custom values',
                     help='Comma-separated numbers or expressions of other parameters',
                     tip='Values the swept parameter takes with Custom values spacing, one run each, in this order.\n\n'
                         'Separate them with commas. Each can be a number or an expression of other parameters, such '
                         'as 500*nm.')
SWEEP_FORM_PARAMS = (SWEEP_LOWER, SWEEP_UPPER, SWEEP_COUNT, SWEEP_SPACING, SWEEP_VALUES)
SWEEP_PREVIEW_VALUES = 6   # values listed in the sweep preview line before '...'
SWEEP_KEEP_FIELDS_LABEL = 'Keep fields of every value'
SWEEP_KEEP_FIELDS_TIP = ('Keep the stored snapshots of every sweep value, not only those of the last one, so the Field '
                         'tab can show each value.\n\n'
                         'Takes memory: past 1 GB in total only the final snapshot of each value is kept.')
SWEEP_CONTINUE_LABEL = 'Continue from the previous value (hysteresis)'
SWEEP_CONTINUE_TIP = ('Start each value from the converged state of the value before and change the loads, held '
                      'displacements and temperatures from there, with the plastic strain, contact and friction the '
                      'body has by then.\n\n'
                      'Values that go up and down again (60, 80, 100, 80, 60) show both branches of a snap disc or a '
                      'buckling beam. Off: every value starts from the undeformed body and does not depend on the '
                      'order. For nonlinear solids in a stationary study.')
SWEEP_REUSE_BUILD_LABEL = 'Keep the build between values'
SWEEP_REUSE_BUILD_TIP = ('Build the model once and only change the loads for each value, which saves the build and the '
                         'meshing of every later value.\n\n'
                         'Works when the swept parameter changes only loads, prescribed displacements, results, '
                         'study settings, the wavelength of a frequency-domain optics physics or the Bloch wave '
                         'vector of a solid or membrane on a triangle or tetrahedron mesh; any other use is reported '
                         'as an error. A nonlinear solid starts '
                         'each value from the previous solution.')
_PEAK_ON = (('peak_on', (True,)),)
SWEEP_PEAK_ON = Param('peak_on', 'bool', False, label='Search the peak between the values',
                      help='After the sweep values, run more values by itself until the extremum of a derived value is '
                           'known',
                      tip='After the values above the sweep goes on by itself: each further run is placed where it '
                          'tells most about the largest (or smallest) value of a derived value, until its position, '
                          'height and width are known.\n\n'
                          'The Log and the run report give the peak. Switch on Keep the build between values where '
                          'the swept parameter allows it: each run then costs a solve.')
SWEEP_PEAK_KIND = Param('peak_kind', 'choice', 'max', label='Look for', choices=('max', 'min'),
                        choice_labels=(('max', 'Largest value'), ('min', 'Smallest value')), visible_if=_PEAK_ON,
                        help='The maximum or the minimum of the derived value',
                        tip='The smallest value is for dips: the transmission of a ring at resonance, a reflection '
                            'minimum.')
SWEEP_PEAK_SHAPE = Param('peak_shape', 'choice', 'line', label='Shape', choices=('line', 'smooth'),
                         choice_labels=(('line', 'Resonance line'), ('smooth', 'Any smooth hump')),
                         visible_if=_PEAK_ON,
                         help='line: Lorentzian or Fano line on a straight background; smooth: parabolas around the '
                              'extremum',
                         tip='Resonance line: one line of Lorentz or Fano shape on a slowly changing background. Its '
                             'centre, width and Q come from a fit, which also finds a line much narrower than the '
                             'distance of the sweep values. At least 5 sweep values.\n\n'
                             'Any smooth hump: an optimum over a length or an angle, or an efficiency with another '
                             'shape. The width is taken at half the height. At least 3 sweep values, one of them on '
                             'the hump.')
SWEEP_PEAK_TOLERANCE = Param('peak_tolerance', 'float', 0.01, label='Tolerance (share of the width)',
                             visible_if=_PEAK_ON, help='Largest change of position and width between two fits, as a '
                                                       'share of the width',
                             tip='The search ends when position, centre and width change by less than this share of '
                                 'the width from one run to the next; 0.01 is 1 % of the width.')
SWEEP_PEAK_RUNS = Param('peak_runs', 'int', 20, label='Further runs at most', min=1, visible_if=_PEAK_ON,
                        help='Runs after the sweep values; without a settled peak by then the search is reported as '
                             'failed',
                        tip='A resonance line usually needs 3 to 8. When the peak is not settled by then, the run is '
                            'reported as partial and tells what the values show.')
STUDY_TYPE_TIP = 'Settings that the new study type does not use are dropped'
STORED_FIELDS_HINT = ('Fields saved at each output time. With none checked, every field is saved; check some to save '
                      'memory.')
STORED_CUTS = Param('stored_cuts', 'float', None, label='Extra cut planes', unit='m',
                    help="Cut planes ['x' | 'y' | 'z', position m] the snapshots store besides the mid-height z cut",
                    tip='Planes through the 3D model whose stored fields are saved at each output time, in addition '
                        'to the horizontal plane at mid-height.\n\n'
                        'Write each as "axis, position" and separate them with ";", for example "z, 1e-6; x, '
                        'width/2". The axis is the direction the plane faces (z = horizontal plane), the position a '
                        'number or an expression of parameters in metres; the plane runs through the mesh cells at '
                        'that position.\n\n'
                        'Pick one under Results with Cut plane to replay its snapshots.')
CUT_SAMPLES = Param('cut_samples', 'int', None, label='Picture points of cut planes', min=97, optional=True,
                    help='Tetrahedron meshes: points along the longest side of the model window in the pictures of cut '
                         'planes; null = 96. Pictures only, no result changes',
                    tip='How finely the pictures of cut planes are drawn on a mesh of tetrahedra: the number of points '
                        'along the longest side of the model window. Empty means 96.\n\n'
                        'Raise it when small details look blurred or stepped: a 4 um window needs 400 points for 10 nm '
                        'per point. It changes only what you see, never a computed number.\n\n'
                        'Results on the screen are drawn again at once; a run saves its cut planes with the points set '
                        'when it starts. Twice as many points take four times the memory and time: 400 points take '
                        'about a second per plane and field map. A run with many output times reaches the 1 GB limit '
                        'of its saved fields sooner.')
STORED_CUTS_PLACEHOLDER = 'z, 1e-6; x, width/2; ...'
# Study 'Mesh refinement' group (StudySpec.adaptation, S7.7; industry-standard adaptation and error estimates):
# AdaptationSpec attribute -> (row label, tooltip)
ADAPTATION_METHOD_LABELS = {'adaptive': 'Adaptive: refine where the estimated error is largest',
                            'uniform': 'Uniform: refine everywhere (a mesh-convergence check)'}
ADAPTATION_ROWS = {
    'method': ('Method', 'How each refinement level makes the meshes finer.\n\n'
                         '- Adaptive: an error estimate of the solution marks where cells, triangles or '
                         'tetrahedra are made smaller; elsewhere they stay as they are.\n'
                         '- Uniform: every cell size shrinks by the same factor, which shows how the result converges '
                         'as the whole mesh gets finer.'),
    'target': ('Stop on derived value', 'Derived value watched from level to level: the refinement stops when it '
                                        'changes by no more than the tolerance. The Convergence tab of Results lists '
                                        'it for every level. With a scattering-parameter stop switched on it may be '
                                        'None: the scattering parameters alone decide.'),
    'delta_s': ('Stop on scattering-parameter change', 'Models with ports: the refinement stops when no scattering '
                                                       'parameter changes by more than this from one level to the '
                                                       'next, at any computed frequency (largest change of any '
                                                       'entry), for example 0.02. Together with a derived value both '
                                                       'must settle. Off: only the derived value decides.'),
    'tolerance': ('Tolerance (relative)', 'Largest change of the watched derived value between two levels, relative '
                                          'to its value, at which it counts as converged; for example 0.001 for 0.1 %.'),
    'max_levels': ('Maximum number of refinements', 'Refinement levels after the first run on the model meshes. '
                                                    'Reaching it without convergence gives a warning.'),
    'growth': ('Cell count growth per level', 'Factor by which the number of cells or triangles grows from one level '
                                              'to the next, for example 1.7. Larger factors need fewer levels, but '
                                              'each level costs more.'),
    'meshes': ('Meshes', 'Meshes that are refined. With none ticked, every mesh the physics use is refined.'),
    'max_cells': ('Maximum number of cells', 'The refinement stops before a level whose meshes would have more cells '
                                             'or triangles than this in total. The memory of the computer always '
                                             'limits it too.'),
    'anisotropic': ('Refine x and y separately', 'Rectangular cells: make cells narrower only along the direction in '
                                                 'which the estimated error is largest, so a thin layer is refined '
                                                 'across it but not along it. Off: both directions alike.'),
    'keep_levels': ('Keep fields of every level', 'Keep the stored snapshots of every refinement level, not only those '
                                                  'of the last one, so the Field tab can show each level (their labels '
                                                  'start with the level).'),
}
ADAPTATION_TIP = ('Repeats the study on finer and finer meshes until a derived value stops changing, and reports how it '
                  'converged (Results, Convergence tab).\n\n'
                  'The results shown are those of the last level. Keep adapted mesh in the Convergence tab adds its '
                  'mesh to the model.')
ADAPTATION_OFF_HINT = 'Run the study again on finer meshes until a derived value stops changing.'
ADAPTATION_NO_TARGET_LABEL = 'None (scattering parameters alone)'
ADAPTATION_MAX_LEVELS = 100      # 'Maximum number of refinements' range: 1 .. this
MAX_SPIN_INT = 2_147_483_647     # largest value of a Qt spin box ('Maximum number of cells')
DEFAULT_DELTA_S = 0.02           # AdaptationSpec.delta_s when the scattering-parameter stop is switched on


def study_adaptation(spec):
    """spec.study.adaptation; KeyError when the study has none (a form refresher then rebuilds the form)."""
    if spec.study.adaptation is None:
        raise KeyError('the study has no mesh refinement')
    return spec.study.adaptation


def sweep_form_values(sweep) -> dict:
    """Values of the sweep range form (bounds, points, spacing, custom values) of a SweepSpec."""
    return {param.name: getattr(sweep, param.name) for param in SWEEP_FORM_PARAMS}


def sweep_peak_params(spec) -> tuple:
    """Params of the peak search rows of a sweep: the switch, the derived value (its choices are the model's) and the
    search settings (shown while it is on)."""
    names = tuple(derived.name for derived in spec.derived_values)
    chosen = spec.study.sweep.peak_value
    choices = names + ((chosen,) if chosen not in names + ('',) else ()) or ('',)
    value = Param('peak_value', 'choice', choices[0], label='Derived value', choices=choices, visible_if=_PEAK_ON,
                  help='Derived value whose extremum is searched',
                  tip='The derived value (Results) whose largest or smallest value over the swept parameter is wanted, '
                      'such as the power at a monitor, a port transmission or a conversion efficiency.')
    return SWEEP_PEAK_ON, value, SWEEP_PEAK_KIND, SWEEP_PEAK_SHAPE, SWEEP_PEAK_TOLERANCE, SWEEP_PEAK_RUNS


def sweep_peak_values(sweep) -> dict:
    """Values of the sweep_peak_params rows."""
    return {'peak_on': bool(sweep.peak_value), **{name: getattr(sweep, name) for name in
                                                  ('peak_value', 'peak_kind', 'peak_shape', 'peak_tolerance',
                                                   'peak_runs')}}


def sweep_row_enabled(sweep, name) -> bool:
    """Whether the sweep range row `name` is used by the sweep's spacing (custom values: only the list)."""
    return (sweep.spacing == 'list') == (name == 'values')


def sweep_preview(sweep, parameters) -> str:
    """'n runs: v1, v2, ..., vn' of the sweep at the current parameter values, or why they do not evaluate."""
    points = sweep.point_values()
    if not points:
        return 'No sweep values yet.'
    try:
        swept_numbers = [evaluate_scalar(point, parameters) for point in points]
    except ExpressionError as exc:
        return f'Sweep values not evaluated: {error_message(exc)}'
    shown = [display_number(number) for number in swept_numbers]
    if len(shown) > SWEEP_PREVIEW_VALUES:
        shown = shown[:SWEEP_PREVIEW_VALUES - 1] + ['...', shown[-1]]
    return f"{len(swept_numbers)} run{'s' if len(swept_numbers) != 1 else ''}: " + ', '.join(shown)


def sweep_off_hint(spec) -> tuple:
    """(hint, enabled) of the switched-off 'Parameter sweep' group: it needs a parameter, no estimation and no parameter
    study."""
    estimating, studying = spec.study.estimation is not None, spec.study.parameter_study is not None
    return ('Repeat the study for several values of one parameter.'
            + ('' if spec.parameters else ' Add a parameter first.')
            + (' Not available together with parameter estimation.' if estimating else '')
            + (' Not available together with a parameter study.' if studying else ''),
            bool(spec.parameters) and not estimating and not studying)


def adaptation_blocker(spec, registry) -> str:
    """Why mesh refinement cannot be switched on for the study of spec (validation's S7.7 rules), '' when it can."""
    try:
        study_type = registry.study_type(spec.study.type)
    except KeyError:
        return 'Choose a known study type first.'
    if not study_type.supports_adaptation:
        return f'The {study_type.label} study does not refine meshes.'
    if spec.study.sweep is not None:
        return 'Not available together with a parameter sweep.'
    if spec.study.estimation is not None:
        return 'Not available together with parameter estimation (refine the mesh first, then estimate on it).'
    if spec.study.parameter_study is not None:
        return 'Not available together with a parameter study (refine the mesh first, then study the spread on it).'
    if isinstance(spec.study.settings, dict) and spec.study.settings.get('parity_sectors') is True:
        return 'Not available together with parity sectors.'
    return ''


def adaptation_target_entries(spec, adaptation) -> list:
    """(value, label) of the 'Stop on derived value' choices: the derived values, and None ('') while the
    scattering-parameter stop is on (validation allows no target only with it)."""
    entries = [(derived.name, derived.name) for derived in spec.derived_values]
    if adaptation.delta_s is not None:
        entries.append(('', ADAPTATION_NO_TARGET_LABEL))
    return entries


def adaptation_meshes_shown(spec, adaptation) -> list:
    """Mesh names the refinement 'Meshes' list offers (the meshes in use), or None when the row is hidden (one mesh
    and none set: shown only while set, to clear it)."""
    used = [mesh_spec.name for mesh_spec in spec.used_meshes()]
    return used if len(used) > 1 or adaptation.meshes else None


def stored_field_entries(spec, registry) -> list:
    """(key, label, tip) of every output field the study stores ('physics.field'), as the Stored fields list."""
    entries = []
    for physics, physics_type in known_physics(spec, registry):
        for info in physics_type.output_fields:
            if not info.available_in(spec.study.type):
                continue   # e.g. harmonic FDTD phasors exist only in a frequency_domain study
            key = f'{physics.name}.{info.name}'
            label = f'{physics.name}: {info.label}' + ('  (main field)' if info.primary else '')
            entries.append((key, label, key + (f'\nunit: {info.unit}' if info.unit else '')))
    return entries


def stored_cuts_shown(spec) -> bool:
    """The 'Stored cut planes' group: 3D models, and 2D ones only while set (to clear them)."""
    return bool(spec.is_3d or spec.study.stored_cuts)


def cut_samples_shown(spec) -> bool:
    """The 'Picture points of cut planes' row: models with a tetrahedron mesh, others only while set (to clear it)."""
    return spec.study.cut_samples is not None or any(mesh.kind == TETRAHEDRON_MESH for mesh in spec.used_meshes())


def stored_cuts_hint(spec) -> str:
    return ('3D models: the stored fields of these planes are saved too (besides the mid-height horizontal plane).'
            if spec.is_3d else 'Cut planes apply to 3D models only: clear them.')


# ---- edits: apply(spec) functions of document.mutate (section 'study') ----
def study_type_edit(registry, type_name):
    """apply of 'Set study type': settings the new type does not know are dropped."""
    def apply(spec):
        known = {param.name for param in registry.study_type(type_name).params}
        spec.study.type = type_name
        spec.study.settings = {key: value for key, value in spec.study.settings.items() if key in known}
    return apply


def sweep_toggle(checked):
    """apply of 'Parameter sweep' on / off: on starts from the first parameter's value up to twice it (a 0 or
    unresolved value: 1 .. 2); ValueError without a parameter or with a parameter estimation or study."""
    def apply(spec):
        if not checked:
            spec.study.sweep = None
        elif spec.study.sweep is None:
            if not spec.parameters:
                raise ValueError('add a parameter first')
            if spec.study.estimation is not None:
                raise ValueError('not available together with parameter estimation')
            if spec.study.parameter_study is not None:
                raise ValueError('not available together with a parameter study')
            first = spec.parameters[0]
            value = evaluate_parameters(spec.parameters, errors={}).get(first.name)
            lower, upper = ((first.expression, f'2*({first.expression})') if value   # 0 / unresolved: no 0..0 range
                            else ('1', '2'))
            spec.study.sweep = SweepSpec(parameter=first.name, values=[first.expression], spacing='linear',
                                         lower=lower, upper=upper)
    return apply


def sweep_attribute_edit(attribute, value):
    """apply of 'Set sweep <attribute>': switching to custom values starts from the range's points, back to a range
    takes a custom list's ends and length; 'peak_on' takes the first derived value or clears it (KeyError without a
    sweep, ValueError without a derived value)."""
    def apply(spec):
        sweep = spec.study.sweep
        if sweep is None:
            raise KeyError('the study has no parameter sweep')
        if attribute == 'spacing' and value == 'list' and not sweep.values:   # start from the range's points
            sweep.values = sweep.point_values()
        elif attribute == 'spacing' and value != 'list' and (sweep.lower is None or sweep.upper is None) \
                and sweep.values:   # a custom list's ends and length become the range
            sweep.lower, sweep.upper, sweep.count = sweep.values[0], sweep.values[-1], len(sweep.values)
        elif attribute == 'peak_on':
            if value and not spec.derived_values:
                raise ValueError('add a derived value first (Results): the search looks for its largest value')
            sweep.peak_value = (sweep.peak_value or spec.derived_values[0].name) if value else ''
            return
        setattr(sweep, attribute, value)
    return apply


def adaptation_toggle(registry, checked):
    """apply of 'Mesh refinement' on / off (ValueError with the adaptation_blocker reason); without a derived value
    the scattering-parameter stop alone (validation accepts target '' with it)."""
    def apply(spec):
        if not checked:
            spec.study.adaptation = None
        elif spec.study.adaptation is None:
            blocker = adaptation_blocker(spec, registry)
            if blocker:
                raise ValueError(blocker)
            spec.study.adaptation = (AdaptationSpec(target=spec.derived_values[0].name) if spec.derived_values
                                     else AdaptationSpec(target='', delta_s=DEFAULT_DELTA_S))
    return apply


def adaptation_attribute_edit(attribute, value):
    """(apply, label) of setting one AdaptationSpec field; switching the scattering-parameter stop off without a
    target picks the first derived value."""
    def apply(spec):
        adaptation = study_adaptation(spec)
        setattr(adaptation, attribute, value)
        if attribute == 'delta_s' and value is None and adaptation.target == '' and spec.derived_values:
            adaptation.target = spec.derived_values[0].name   # no target is valid only with the S stop
    return apply, f'Set mesh refinement {ADAPTATION_ROWS[attribute][0].lower()}'
