"""Model-layer pieces of the piezoelectric 2D solid (solid_mechanics with piezoelectric on: piezo.py on a tensor mesh,
piezo_triangles.py on triangles): the electrode features with their loads and values of time t, the electrode_signal
monitor (voltage, charge and current versus time), the rules of the triangle solid and the memory items of the coupled
operator. definition.py wires them into the type; the tetrahedra twins live in definition3d."""
import numpy as np

from ...core.constants import FACES, TENSOR_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, INT32_BYTES
from ...model.definition_helpers import evaluates_to, is_axisymmetric, merged_materials
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                             FeatureType, Issue, Param, feature_path)
from .definition_bloch2d import periodic_axes_2d
from .definition_common import (ELECTRODE_CONNECTION_HELP, ELECTRODE_VOLTAGE_HELP, MODAL_STUDIES, OUTLINE_SHARE,
                                electrode_result,
                                outer_faces, plain_value)
from .definition_dynamics import _time_valued_features, steps_in_time, time_values, timed
from .definition_gas_film import gas_films
from .materials import LOSS_ARRAYS
from .piezo import ELECTRODE_CONNECTIONS, RESISTIVE_LOAD

ELECTRODE_FEATURE_NAMES = ('electrode', 'electrode_domain')
ELECTRODE_SIGNAL_FEATURE = 'electrode_signal'
ELECTRODE_TIME_VALUES = ('voltage', 'charge')   # electrode params that may use time t (triangles)
SIGNAL_SERIES = ('voltage', 'charge', 'current')
_BOTH_GRIDS = (TENSOR_MESH, TRIANGLE_MESH)
_STRUCTURE_COUPLING = 'structure_coupling'      # = acoustics.definition_coupling.FEATURE
_BRILLOUIN = 'brillouin_scattering'             # = definition_brillouin.BRILLOUIN_FEATURE
_STUDIES = (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY)   # on triangles
_ELECTRIC_NODAL_OUTPUTS = 3                     # electric_potential, electric_field_x / _y (piezo_triangles)
_COMPLEX_CSR_ENTRY_BYTES = 16 + INT32_BYTES


# ---- electrode features ----
def _attach_electrode(ctx, solver, feature_spec, values, add):
    """add(values, options) after the values of t are taken at t = 0; triangles: a follower re-sets them at the time of
    every quasi-static solve and at the end of every dynamic step."""
    from .piezo_triangles import PiezoSolidFEMPhysics   # lazy: the solver stack
    triangles = isinstance(solver, PiezoSolidFEMPhysics)
    values, functions = time_values(ctx, values, ELECTRODE_TIME_VALUES)
    if not triangles and (functions or values['connection'] == RESISTIVE_LOAD):
        raise ValueError(f"electrode '{feature_spec.name}': a value of time t and connection {RESISTIVE_LOAD} need the "
                         'solid on a triangle mesh')
    electrode = add(values, {'load_resistance': values['load_resistance']} if triangles else {})
    if functions:
        names = tuple(functions)

        def values_at(t):
            return tuple(functions[name](t) for name in names)

        def set_drive(*new):
            solver.set_electrode_drive(feature_spec.name, **dict(zip(names, new)))
        solver.add_time_follower(values_at, set_drive)
    return electrode


def _apply_electrode(ctx, solver, feature_spec, values, selection):
    """Electrode on the selected outer faces (None when piezoelectric is off: validation warns)."""
    if not solver.piezoelectric:
        return None
    return _attach_electrode(ctx, solver, feature_spec, values, lambda values, options: solver.add_face_electrode(
        feature_spec.name, selection.outer_faces, values['connection'], values['voltage'], values['charge'],
        **options))


def _apply_electrode_domain(ctx, solver, feature_spec, values, selection):
    """Electrode on every node of the selected cells (None when piezoelectric is off)."""
    if not solver.piezoelectric:
        return None
    mask = ctx.domain_mask(selection.entities)
    return _attach_electrode(ctx, solver, feature_spec, values, lambda values, options: solver.add_cell_electrode(
        feature_spec.name, mask, values['connection'], values['voltage'], values['charge'], **options))


def _charge_unit(solver) -> str:
    """C for whole rings (axisymmetric), else per m of depth."""
    return 'C' if getattr(solver, '_axisymmetric', False) else 'C/m'


def _electrode_result(session, solver, electrode, feature_spec, options):
    return electrode_result(session, solver, electrode, feature_spec, options, _charge_unit(solver))


_ELECTRODE_PARAMS = timed((
    Param('connection', 'choice', 'voltage', label='Connection', choices=ELECTRODE_CONNECTIONS + (RESISTIVE_LOAD,),
          choice_labels=(('voltage', 'Fixed voltage'), ('floating', 'Floating (isolated)'),
                         (RESISTIVE_LOAD, 'Resistor to ground')),
          help=f'{ELECTRODE_CONNECTION_HELP} resistive_load (triangle mesh): one shared potential V tied to ground '
               'through load_resistance R, j omega Q = -V / R (exp(+j omega t)), Q the charge of the drawn thickness '
               '(1 m of depth without one; axisymmetric: the whole ring); eigenfrequency (target_frequency > 0, no '
               'PML): damped complex modes, energy_decay_rate = 2 Im omega = kappa_e of a line of impedance R (pencil '
               'frozen at the target, each mode Newton-refined); frequency_response: it loads the driven response; '
               'static and dynamic studies refuse it.',
          tip='Fixed voltage: the electrode is held at the voltage (or shorted to ground in an eigenfrequency study).'
              '\n\nFloating: the electrode is isolated, its voltage follows from the charge on it (open circuit in an '
              'eigenfrequency study).\n\nResistor to ground: the electrode drains through a resistor, which damps the '
              'vibrations; triangle mesh, eigenfrequency and frequency response studies only.'),
    Param('voltage', 'float', 0.0, label='Voltage', unit='V',
          help=f'{ELECTRODE_VOLTAGE_HELP} Triangle mesh, {TIME_DEPENDENT_STUDY} study: may be an expression of t '
               '(re-set at each quasi-static solve, at the end of each dynamic step; its value at t = 0 elsewhere).',
          tip='Voltage applied to the electrode; 0 is ground.'),
    Param('charge', 'float', 0.0, label='Charge', unit='C/m',
          help='Net free charge per m of depth (axisymmetric: C, the whole ring) on a floating electrode in a static '
               'or time-dependent solve (its voltage follows) and the amplitude in a frequency response on triangles; '
               'ignored otherwise (eigenfrequency: 0). Triangle mesh: may be an expression of t, as voltage.',
          tip='Electric charge put on an isolated electrode, per metre of depth.'),
    Param('load_resistance', 'float', 50.0, label='Load resistance', unit='Ohm', min=0.0,
          visible_if=(('connection', (RESISTIVE_LOAD,)),),
          help='Resistance of a resistive_load electrode to ground, > 0 (typical: 50 Ohm, a matched line).',
          tip='Resistance between the electrode and ground, for example 50 Ohm for a transmission line.'),
), ELECTRODE_TIME_VALUES)
_RESULT_TEXT = (
    "Result 'table' of the latest static solve or time step (triangles: also of a shown real vibration mode, per its 1 "
    'm peak displacement), row [feature, V, Q] (V, C/m; axisymmetric C), extras V, Q: the potential and the net free '
    'charge per m of depth (Q = -sum of the phi rows of A x over its nodes, the discrete Gauss law; a driven electrode '
    'against ground: Q / V = capacitance per m). In a Bloch cell: the charge of this cell\'s part.')
_RULES_TEXT = (
    'Piezoelectric only (else ignored, validation warning): one equipotential, connection voltage, floating or '
    '(triangle mesh) resistive_load. Two electrodes must not share a node (adjacent faces share a corner: build error; '
    'select both in one feature). Its nodes keep their supports and loads (a thin film without stiffness).')
ELECTRODE_FEATURES_2D = (
    FeatureType('electrode', 'Electrode', 'boundary_condition', 'boundary', allow_interior=False,
                params=_ELECTRODE_PARAMS, result_kind='table',
                summary='Puts an electrode on the selected domain edges of a piezoelectric solid: a fixed voltage, '
                        'ground, or an isolated electrode.',
                description=f'Electrode on outer faces (every node, corners included). {_RULES_TEXT} {_RESULT_TEXT}',
                apply=_apply_electrode, result=_electrode_result, grids=_BOTH_GRIDS),
    FeatureType('electrode_domain', 'Electrode (domain)', 'domain_condition', 'domain', params=_ELECTRODE_PARAMS,
                result_kind='table',
                summary='Makes the selected domains (for example a drawn metal film) one electrode of a piezoelectric '
                        'solid.',
                description='Electrode on every node of the selected cells (a drawn metal electrode: give it '
                            'stiffness and density, or none). Rules and result as electrode.',
                apply=_apply_electrode_domain, result=_electrode_result, grids=_BOTH_GRIDS),
)


# ---- electrode_signal feature (triangles) ----
def _apply_signal(ctx, solver, feature_spec, values, selection):
    """The electrode's name (None when piezoelectric is off: validation error)."""
    return values['electrode'] if solver.piezoelectric else None


def _signal_result(session, solver, electrode, feature_spec, options):
    if electrode is None:
        raise ValueError(f"{ELECTRODE_SIGNAL_FEATURE} '{feature_spec.name}': piezoelectric is off")
    records = solver.electrode_records.get(electrode)
    if not records:
        from ...core.solver_base import ResultNotSolved
        raise ResultNotSolved(f"{ELECTRODE_SIGNAL_FEATURE} '{feature_spec.name}': electrode '{electrode}' has no "
                              'record yet (a static solve or a time step writes one)')
    times, *columns = (np.array(column, dtype=np.float64) for column in zip(*records))
    charge = _charge_unit(solver)
    return {'kind': 'xy', 'x': times, 'x_label': 'Time', 'x_unit': 's', 'y_label': 'Electrode signal',
            'series': dict(zip(SIGNAL_SERIES, columns)),
            'series_units': dict(zip(SIGNAL_SERIES, ('V', charge, charge.replace('C', 'A')))), 'electrode': electrode}


def _electrode_names(physics_spec) -> list:
    return [feature.name for feature in physics_spec.features
            if feature.enabled and feature.type in ELECTRODE_FEATURE_NAMES]


def _validate_signal(vctx, physics_spec, feature_spec, values):
    """Errors: no enabled electrode of that name, piezoelectric off. Warning: a study without time."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    names = _electrode_names(physics_spec)
    if values['electrode'] not in names:
        issues.append(Issue('error', path, f"electrode '{values['electrode']}' is no enabled electrode of "
                                           f"'{physics_spec.name}' (enabled: {', '.join(names) or 'none'})"))
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    if not settings.get('piezoelectric'):
        issues.append(Issue('error', path, f'{ELECTRODE_SIGNAL_FEATURE} needs the piezoelectric setting of the solid'))
    if vctx.study_type != TIME_DEPENDENT_STUDY:
        issues.append(Issue('warning', path, f'{ELECTRODE_SIGNAL_FEATURE} is a record over time '
                                             f'({TIME_DEPENDENT_STUDY} study); this model runs {vctx.study_type}'))
    return issues


ELECTRODE_SIGNAL = FeatureType(
    ELECTRODE_SIGNAL_FEATURE, 'Electrode signal', 'monitor', None, result_kind='xy',
    params=(Param('electrode', 'str', '', label='Electrode',
                  help='Name of the electrode / electrode_domain feature recorded.',
                  tip='Name of the electrode whose voltage, charge and current are recorded.'),),
    summary='Records the voltage, charge and current of an electrode over time, for example the current pulse of a '
            'piezoelectric sensor or the ring-down of a transducer.',
    description=f"Piezoelectric solid on a triangle mesh, {TIME_DEPENDENT_STUDY} study (quasi-static or "
                "time_integration newmark / generalized_alpha). Result 'xy' versus time [s]: "
                f"{', '.join(SIGNAL_SERIES)} (V, C/m, A/m per m of depth; axisymmetric C, A of the whole ring), one "
                'record per solve or step. charge: the net free charge on the electrode at the step end; current: into '
                'the electrode, its mean over the step that ends at the time, (Q_n - Q_n-1) / dt (0 at the first '
                'record), so its time integral is the charge exactly.',
    apply=_apply_signal, result=_signal_result, validate=_validate_signal, grids=(TRIANGLE_MESH,))


# ---- validation ----
def _loaded_electrodes(vctx, physics_spec, feature_type) -> list:
    """[(feature, resolved values)] of the enabled resistive_load electrodes (feature_type(name) -> FeatureType)."""
    loaded = []
    for feature in physics_spec.features:
        if not (feature.enabled and feature.type in ELECTRODE_FEATURE_NAMES):
            continue
        values = vctx.values(feature_type(feature.type).params, feature.params)
        if values is not None and values['connection'] == RESISTIVE_LOAD:
            loaded.append((feature, values))
    return loaded


def electrode_issues_2d(vctx, physics_spec, settings_values, feature_type, pml_faces, triangles) -> list:
    """Errors per electrode: a value of t or a resistive_load on a tensor mesh; a load with R <= 0, outside the
    eigenfrequency / frequency_response studies, at target_frequency 0, in a Bloch cell or beside an elastic PML in an
    eigenfrequency study; an electrode on a PML face."""
    issues = []
    if not triangles:
        issues.extend(Issue('error', feature_path(physics_spec, feature),
                            'a value of time t needs a triangle mesh (the rectangular-cell solid has no time-dependent '
                            'electrodes)')
                      for feature in _time_valued_features(physics_spec, ELECTRODE_TIME_VALUES)
                      if feature.type in ELECTRODE_FEATURE_NAMES)
    for feature, values in _loaded_electrodes(vctx, physics_spec, feature_type):
        path = feature_path(physics_spec, feature)
        what = f'connection {RESISTIVE_LOAD}'
        if not triangles:
            issues.append(Issue('error', path, f"{what} needs a triangle mesh (MeshSpec kind 'triangles')"))
            continue
        resistance = plain_value(values['load_resistance'], vctx.parameters)
        if resistance is not None and not resistance > 0.0:
            issues.append(Issue('error', path, f'load_resistance = {resistance:.4g} Ohm: a {RESISTIVE_LOAD} needs R '
                                               '> 0 (a short circuit is connection voltage at 0 V)'))
        if vctx.study_type not in (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY):
            issues.append(Issue('error', path, f'{what} is solved by the {EIGENFREQUENCY_STUDY} and '
                                               f'{FREQUENCY_RESPONSE_STUDY} studies only (this model runs '
                                               f'{vctx.study_type}): use connection voltage or floating'))
        if vctx.study_type == EIGENFREQUENCY_STUDY:
            if not settings_values.get('target_frequency'):
                issues.append(Issue('error', path, f'{what} needs target_frequency > 0: the load term j / (omega R) is '
                                                   'evaluated at the target, so set it near the wanted mode'))
            if pml_faces:
                issues.append(Issue('error', path, f'{what} is not available with an elastic PML in an '
                                                   f'{EIGENFREQUENCY_STUDY} study: solve the '
                                                   f'{FREQUENCY_RESPONSE_STUDY}, or the modes with the electrode '
                                                   'shorted'))
            if periodic_axes_2d(settings_values):
                issues.append(Issue('error', path, f'{what} is not available for the modes of a Bloch cell (periodic '
                                                   f'axes): solve the {FREQUENCY_RESPONSE_STUDY}'))
    if triangles and pml_faces:
        for feature in physics_spec.features:
            if not (feature.enabled and feature.type in ELECTRODE_FEATURE_NAMES):
                continue
            held = [face for face in outer_faces(vctx, feature, FACES) if face in pml_faces]
            if held:
                issues.append(Issue('error', feature_path(physics_spec, feature),
                                    f"{feature.type} on the PML face(s) {', '.join(held)}: that face is the inner side "
                                    'of the absorbing ring; select other faces or a drawn object'))
    return issues


def triangle_piezo_issues(vctx, physics_spec, settings_values, path) -> list:
    """Rules of piezoelectric on a triangle mesh (runtime twins in piezo_triangles): errors for a study outside
    _STUDIES, an azimuthal order, gas films, a brillouin_scattering drive, an acoustic structure_coupling and, with the
    dynamic schemes, a dielectric_loss_tangent; an info for what an axisymmetric crystal must be."""
    issues = []
    what = 'a piezoelectric solid on a triangle mesh'
    if vctx.study_type not in _STUDIES:
        remedy = (' (use a tensor mesh for the optomechanics of piezoelectric modes)'
                  if vctx.study_type in MODAL_STUDIES else '')
        issues.append(Issue('error', path, f"{what} runs the {', '.join(_STUDIES)} studies, not "
                                           f'{vctx.study_type}{remedy}'))
    if settings_values.get('azimuthal_order') and is_axisymmetric(settings_values):
        issues.append(Issue('error', path, f'{what} takes azimuthal_order 0 only (the potential of cos(m phi) motion '
                                           'is not modelled): set it to 0'))
    issues.extend(Issue('error', feature_path(physics_spec, feature), f'{feature.type} is not available on {what}')
                  for feature in gas_films(physics_spec))
    issues.extend(Issue('error', feature_path(physics_spec, feature), f'{feature.type} is not available on {what}')
                  for feature in physics_spec.features if feature.enabled and feature.type == _BRILLOUIN)
    for other in vctx.spec.physics:
        issues.extend(Issue('error', feature_path(other, feature), f"the solid '{physics_spec.name}' is piezoelectric: "
                                                                   'not with a structure coupling (set piezoelectric '
                                                                   'off)')
                      for feature in other.features
                      if feature.enabled and feature.type == _STRUCTURE_COUPLING and isinstance(feature.params, dict)
                      and feature.params.get('solid_physics') == physics_spec.name)
    if steps_in_time(settings_values) and vctx.study_type == TIME_DEPENDENT_STUDY:
        issues.extend(Issue('error', ('material', material.name),
                            f"material '{material.name}' sets dielectric_loss_tangent: a hysteretic loss has no causal "
                            f"time-domain form, so time_integration {settings_values.get('time_integration')} refuses "
                            'it (leave it out)')
                      for material, properties, _ in merged_materials(vctx)
                      if properties is not None and material.selection
                      and evaluates_to(properties.get(LOSS_ARRAYS[1]), vctx.parameters, lambda value: value != 0.0))
    if is_axisymmetric(settings_values):
        issues.append(Issue('info', path, 'piezoelectric, axisymmetric: the material constants are taken along (r, z, '
                                          'hoop) at every angle, so they must be transversely isotropic about the axis '
                                          '(a ceramic poled along y, a c-axis wurtzite film: piezo_e21 = piezo_e23, '
                                          'piezo_e22, piezo_e16); the build refuses others'))
    return issues


# ---- memory estimate ----
def coupled_memory_items(elements, local, scalar_dofs, entries, stretched) -> tuple:
    """(host items of the coupled operator, those of the electric outputs) of a triangle solid beside the matrices its
    estimator books over 3 unknowns per node; entries: of that coupled CSR; stretched: an elastic PML."""
    csr = (FLOAT64_BYTES + INT32_BYTES) * entries
    operator = [('piezoelectric coupled operator, G^T A G and its free restriction (float64 CSR)', 3 * csr),
                ('piezoelectric element tensors e, eps and the coupling / dielectric COO batches',
                 (8 + 4 + 3 * 3 * local * local) * FLOAT64_BYTES * elements)]
    if stretched:
        operator.append(('piezoelectric stretched PML operator, its G^T A G and free restriction (complex CSR)',
                         3 * _COMPLEX_CSR_ENTRY_BYTES * entries))
    outputs = [(f'electric nodal outputs ({_ELECTRIC_NODAL_OUTPUTS} x float64) and their element point values',
                _ELECTRIC_NODAL_OUTPUTS * FLOAT64_BYTES * (scalar_dofs + (1 + OUTLINE_SHARE) * local * elements))]
    return operator, outputs
