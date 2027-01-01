"""The electrostatic_transducer feature of the FEM solids (solid_mechanics on triangles, solid_mechanics_3d on
tetrahedra): its Params, validation, result and memory / run-time estimates (runtime: electrostatic_bias.py)."""
import math

import numpy as np

from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...fem.diffusion import lagrange_entries_per_dof
from ...model.definition_helpers import element_order
from ...model.expressions import TIME_NAMES, ExpressionError, referenced_names
from ...model.schema import (EIGENFREQUENCY_STUDY, ELECTROSTATIC_PULL_IN_STUDY, FREQUENCY_RESPONSE_STUDY,
                             STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path)
from ...solvers.direct_estimates import mesh_superlu_bytes
from .definition_common import background_context
from .definition_dynamics import time_values
from .electrostatic_bias import CONSTANT_CHARGE, CONSTANT_VOLTAGE, MAX_FORCE_DOFS, SMALL_SIGNALS

TRANSDUCER = 'electrostatic_transducer'
_ELECTROSTATICS = 'electrostatics'                 # = the potential package's type name (not imported)
_ELECTRODE_FEATURES = ('voltage', 'terminal')
_FORCE_COUPLING = 'electrostatic_solid_force'      # = coupling.definitions_ale (not imported)
_MESH_COUPLING = 'moving_mesh_deformation'
STUDIES = (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY,
           ELECTROSTATIC_PULL_IN_STUDY)
PULL_IN_STUDIES = (ELECTROSTATIC_PULL_IN_STUDY,)   # supported_studies addition of the solids
_FIELD_ITERATIONS = 8      # field solves per equilibrium (guess)
_BIAS_POINTS = 7           # equilibria tried until the bias voltage is met (guess)
_STEP_ITERATIONS = 3       # field solves per dynamic step (guess)

_PARAMS = (
    Param('electrostatics', 'ref', '', label='Electrostatics', ref_kind='physics',
          help='Electrostatics physics on the same triangle / tetrahedron mesh. It must solve the gap (a permittivity '
               'and no stiffness there); the solid is an electrode (a terminal feature on it) or a dielectric.',
          tip='The physics that computes the electric field in the gap.'),
    Param('electrode', 'str', '', label='Biased electrode',
          help='Name of the voltage or terminal feature (drive voltage) of that electrostatics whose voltage is the '
               'bias V_dc; the alternating voltage and the current are those of this electrode. Other electrodes '
               'keep their voltages (constant).',
          tip="Name of the electrode that gets the bias voltage. Its voltage is set at the electrode itself, in the "
              'electrostatics.'),
    Param('voltage_scale', 'float', 1.0, label='Voltage factor', unit='1', time_dependent=True,
          help='The electrode is at voltage_scale x its own voltage; an expression of t [s] drives the solid in a '
               'time_dependent study (value at the end of each dynamic step). Other studies use the value at t = 0; '
               'electrostatic_pull_in ignores it.',
          tip='Multiplies the bias voltage. In a time-dependent study it may use t, for example a ramp or a sine.'),
    Param('small_signal', 'choice', CONSTANT_VOLTAGE, label='Electrode during vibration', choices=SMALL_SIGNALS,
          choice_labels=((CONSTANT_VOLTAGE, 'Kept at its voltage'),
                         (CONSTANT_CHARGE, 'Disconnected (constant charge)')),
          help='Electrostatic stiffness of the eigenfrequency and frequency_response studies: constant_voltage = the '
               'electrode follows its source (bias softening), constant_charge = no current flows (+ eta eta^T / C_0: '
               'the antiresonance; no softening between parallel plates). The static bias is the same.',
          tip='Whether the electrode stays connected to its voltage source while the part vibrates.\n\nConnected: the '
              'usual case, the voltage lowers the resonance frequency.'),
    Param('ac_voltage', 'float', 1.0, label='Alternating voltage', unit='V',
          visible_if=(('small_signal', (CONSTANT_VOLTAGE,)),),
          help='Amplitude of the small voltage on top of the bias in a frequency_response study (phase 0): it drives '
               'the solid with eta v, eta = dQ/du at the bias (proportional to V_dc). The response is linear in it. '
               'Other loads of the solid drive at the same frequency; 0 leaves only those.',
          tip='Size of the small alternating voltage that shakes the part in a frequency response study. The response '
              'grows in proportion.'),
    Param('stop_distance', 'float', None, label='Travel to the stop', unit='m', min=0.0, min_exclusive=True,
          optional=True,
          help='Travel after which a rigid frictionless plane stops the solid (every point of its surface facing the '
               'electrode, along the pull direction, counted from the drawn position); it must leave a gap. Read by '
               'electrostatic_pull_in only, for the release voltage: the lowest voltage that still holds the solid '
               'at the stop. No adhesion, linear solid.',
          tip='How far the part can move before it rests on a stop or a dielectric above the electrode. Needed for the '
              'release voltage; leave empty without one.'),
)
_DESCRIPTION = (
    'Couples the solid with the field of an electrostatics physics on the same mesh inside each solve; no moving_mesh '
    'physics or coupling is needed (electrostatic_solid_force on the same solid is refused). The gap mesh follows the '
    'solid and the nodal force is the exact derivative of the discrete field energy. stationary / quasi-static: the '
    'stable equilibrium at the bias (error above pull-in, naming the pull-in voltage). electrostatic_pull_in: '
    'voltage over deflection through pull-in, and the release voltage from a stop. eigenfrequency: modes about the '
    'bias with the electrostatic stiffness K_e (dense over the vertices that feel the field), + the stress stiffness '
    'with stress_stiffening. frequency_response: drive eta v and the current i = j omega (C_0 v + eta . u); its bias '
    'point holds the field, initial stress and thermal strain only, since the loads are the drive. time_dependent with '
    'newmark / generalized_alpha: the force of each step is that of its own end position (iterated); a closing gap '
    'stops the run and names the time (dynamic pull-in). '
    "Result 'xy' by study: pull-in: voltage, charge, capacitance, force over deflection, extras pull_in_voltage, "
    'pull_in_deflection, release_voltage, release_deflection (NaN when not found); eigenfrequency: '
    'motional_capacitance, motional_inductance, coupling_factor over the mode frequency; frequency_response: '
    'voltage, current, admittance and motional_admittance (_re, _im, _abs, _phase); stationary / time_dependent: '
    'voltage, deflection (largest surface displacement), charge, capacitance over t. F, C and A per m of depth for a '
    'planar solid without thickness; model mirror planes count both halves. Not available: axisymmetric, '
    'generalized plane strain, guided modes, piezoelectric, PML and periodic solids, field-dependent permittivity, '
    'surface or volume charge. Curved element edges count as straight for the force.')


# ---- build ----
def _apply(ctx, solver, feature_spec, values, selection):
    """The ElectrostaticBias of the solid (the electrostatics is looked up at its first solve)."""
    from .electrostatic_bias import ElectrostaticBias
    from .structural_dynamics import DynamicSolid
    label = f"{TRANSDUCER} '{feature_spec.name}'"
    if not isinstance(solver, DynamicSolid):
        raise ValueError(f'{label} needs the solid on a triangle or tetrahedron mesh')
    if solver.electrostatic_bias is not None:
        raise ValueError(f"{label}: the solid already has '{solver.electrostatic_bias.name}' (one per solid)")
    values, functions = time_values(ctx, values, ('voltage_scale',))
    scale = float(values['voltage_scale'])
    bias = ElectrostaticBias(solver, feature_spec.name, values['electrostatics'], values['electrode'], ctx.sim.physics,
                             small_signal=values['small_signal'], ac_voltage=values['ac_voltage'],
                             stop_distance=values['stop_distance'], voltage_scale=scale)
    solver.electrostatic_bias = bias
    scale_at = functions.get('voltage_scale', lambda t: scale)
    solver.add_time_follower(lambda t: (t, scale_at(t)), bias.set_voltage_scale)
    return bias


# ---- results ----
def _xy(x, x_label, x_unit, y_label, series, units, **extras):
    return {'kind': 'xy', 'x': np.asarray(x, dtype=np.float64), 'x_label': x_label, 'x_unit': x_unit,
            'y_label': y_label, 'series': {name: np.asarray(values) for name, values in series.items()},
            'series_units': units, **extras}


def _curve_result(bias):
    curve = bias.curve
    points = curve.points
    farad = curve.unit
    per_depth = farad[1:]
    fold = curve.fold
    return _xy([point.deflection for point in points], 'Deflection', 'm', 'Voltage',
               {name: [getattr(point, name) for point in points] for name in ('voltage', 'charge', 'capacitance',
                                                                              'force')},
               {'voltage': 'V', 'charge': f'C{per_depth}', 'capacitance': farad, 'force': f'N{per_depth}'},
               pull_in_voltage=math.nan if fold is None else fold.voltage,
               pull_in_deflection=math.nan if fold is None else fold.deflection,
               release_voltage=curve.release_voltage, release_deflection=curve.release_deflection,
               electrical_gap=bias.gap, warning='; '.join(curve.warnings))


def _result(session, solver, bias, feature_spec, options):
    """The 'xy' result of the study that ran (feature description)."""
    from ...core.harmonic_probe import phasor_series
    study = session.spec.study.type if session.spec.study.solves(solver.name) else STATIONARY_STUDY
    farad = bias.capacitance_unit
    per_depth = farad[1:]
    if study == ELECTROSTATIC_PULL_IN_STUDY:
        if bias.curve is None:
            raise ValueError(f'{bias.label}: not solved yet')
        return _curve_result(bias)
    if study == EIGENFREQUENCY_STUDY:
        table = bias.mode_table()
        point = bias.state[1]
        return _xy(table.pop('frequency'), 'Mode frequency', 'Hz', 'Motional capacitance', table,
                   {'motional_capacitance': farad, 'motional_inductance': f'H{"*m" if per_depth else ""}',
                    'coupling_factor': '1'},
                   voltage=point.voltage, deflection=point.deflection, capacitance=point.capacitance)
    if study == FREQUENCY_RESPONSE_STUDY:
        if not bias.records:
            raise ValueError(f'{bias.label}: no solved frequency yet')
        table = bias.response_table()
        point = bias.state[1]
        frequency = table.pop('frequency')
        order = np.argsort(frequency, kind='stable')
        siemens, ampere = f'S{per_depth}', f'A{per_depth}'
        series, units = {}, {}
        for name, values in table.items():
            unit = {'voltage': 'V', 'current': ampere}.get(name, siemens)
            phasor_series(name, values[order], unit, series, units)
        return _xy(frequency[order], 'Frequency', 'Hz', 'Current', series, units, voltage=point.voltage,
                   deflection=point.deflection, capacitance=point.capacitance)
    if not bias.history:
        raise ValueError(f'{bias.label}: not solved yet')
    time, voltage, deflection, charge, capacitance = np.array(bias.history, dtype=np.float64).T
    return _xy(time, 't', 's', 'Deflection', {'deflection': deflection, 'voltage': voltage, 'charge': charge,
                                              'capacitance': capacitance},
               {'deflection': 'm', 'voltage': 'V', 'charge': f'C{per_depth}', 'capacitance': farad})


# ---- validation ----
def _names_time(value) -> bool:
    """True for a text value (a raw spec param) that uses t."""
    try:
        return isinstance(value, str) and not set(referenced_names(value)).isdisjoint(TIME_NAMES)
    except ExpressionError:   # reported at its own feature
        return False


def _partner_issues(vctx, physics_spec, values, path):
    name = values['electrostatics']
    partner = next((physics for physics in vctx.spec.physics if physics.name == name), None)
    if partner is None or partner.type != _ELECTROSTATICS:
        what = 'is empty' if not name else f"'{name}' is no electrostatics physics of the model"
        return [Issue('error', path, f'electrostatics {what}: name the physics that solves the field in the gap')]
    issues = []
    own, other = vctx.spec.find_mesh(physics_spec), vctx.spec.find_mesh(partner)
    if own is not None and other is not None and own.name != other.name:
        issues.append(Issue('error', path, f"'{name}' is on mesh '{other.name}', this solid on '{own.name}': the "
                                           'transducer needs both on one mesh'))
    electrodes = {feature.name: feature for feature in partner.features
                  if feature.enabled and feature.type in _ELECTRODE_FEATURES}
    electrode = electrodes.get(values['electrode'])
    if electrode is None:
        issues.append(Issue('error', path, f"electrode '{values['electrode']}' is no enabled voltage / terminal "
                                           f"feature of '{name}'; it has {', '.join(electrodes) or 'none'}"))
        return issues
    params = electrode.params if isinstance(electrode.params, dict) else {}
    if params.get('drive', 'voltage') != 'voltage':
        issues.append(Issue('error', path, f"electrode '{electrode.name}' has drive {params.get('drive')}: the bias "
                                           'needs drive voltage'))
    if _names_time(params.get('voltage')):
        issues.append(Issue('error', path, f"the voltage of '{electrode.name}' is an expression of t: give it a "
                                           "constant and put the time dependence into the transducer's voltage_scale"))
    return issues


def _coupling_issues(vctx, physics_spec, values, path):
    issues = []
    for coupling in vctx.spec.couplings:
        if not getattr(coupling, 'enabled', True):
            continue
        if ((coupling.type == _FORCE_COUPLING and coupling.target == physics_spec.name)
                or (coupling.type == _MESH_COUPLING and coupling.target == values['electrostatics'])):
            issues.append(Issue('error', path, f"coupling '{coupling.name}' ({coupling.type}) and this transducer "
                                               'would both move the field or load the solid: remove the coupling '
                                               '(and the moving_mesh physics when nothing else reads it)'))
    return issues


def _validate(vctx, physics_spec, feature_spec, values):
    """Partner, electrode, couplings, study, the solid's settings, one transducer per solid."""
    path = feature_path(physics_spec, feature_spec)
    vctx = background_context(vctx, physics_spec)
    issues = _partner_issues(vctx, physics_spec, values, path) + _coupling_issues(vctx, physics_spec, values, path)
    first = next(feature for feature in physics_spec.features if feature.enabled and feature.type == TRANSDUCER)
    if first.name != feature_spec.name:
        issues.append(Issue('error', path, f"the solid already has the transducer '{first.name}': one per solid"))
    study = vctx.study_type
    if study not in STUDIES:
        issues.append(Issue('error', path, f'the {study} study does not take an electrostatic bias; studies: '
                                           f"{', '.join(STUDIES)}"))
    settings = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings) or {}
    refused = [text for text, flag in (
        ('geometry axisymmetric', settings.get('geometry') == 'axisymmetric'),
        ('out_of_plane generalized_plane_strain', settings.get('out_of_plane') == 'generalized_plane_strain'),
        ('axial_wavenumber (guided modes)', settings.get('axial_wavenumber') is not None),
        ('piezoelectric', settings.get('piezoelectric')), ('formulation mixed', settings.get('formulation') == 'mixed'),
        ('a PML', any(settings.get(f'pml_{side}') for side in ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi'))),
        ('periodic axes', any(settings.get(f'periodic_{axis}') for axis in 'xyz'))) if flag]
    if refused:
        issues.append(Issue('error', path, f"an electrostatic transducer is not available with {', '.join(refused)}"))
    if values['stop_distance'] is not None:
        if study != ELECTROSTATIC_PULL_IN_STUDY:
            issues.append(Issue('info', path, f'stop_distance is read by the {ELECTROSTATIC_PULL_IN_STUDY} study only: '
                                              f'nothing stops the solid in this {study} study'))
        elif settings.get('geometric_nonlinearity'):
            issues.append(Issue('warning', path, 'the release voltage needs a linear solid: with '
                                                 'geometric_nonlinearity it will be missing'))
    if study == EIGENFREQUENCY_STUDY or study == FREQUENCY_RESPONSE_STUDY:
        if not (settings.get('stress_stiffening') or settings.get('geometric_nonlinearity')):
            issues.append(Issue('info', path, 'the modes about the bias hold the electrostatic stiffness only; switch '
                                              'stress_stiffening on to add the stress of the initial, thermal and '
                                              'biased state'))
    return issues


def pull_in_issues(vctx, physics_spec, path, fem_mesh, mesh_text):
    """Errors of a solid in an electrostatic_pull_in study: a tensor mesh, no transducer feature."""
    if background_context(vctx, physics_spec).study_type != ELECTROSTATIC_PULL_IN_STUDY:
        return []
    if not fem_mesh:
        return [Issue('error', path, f'the {ELECTROSTATIC_PULL_IN_STUDY} study needs a {mesh_text} mesh')]
    if any(feature.enabled and feature.type == TRANSDUCER for feature in physics_spec.features):
        return []
    return [Issue('error', path, f'the {ELECTROSTATIC_PULL_IN_STUDY} study needs an {TRANSDUCER} feature on '
                                 f"'{physics_spec.name}' (or leave it out of the study's solved physics)")]


# ---- estimates ----
def _surface_nodes(mesh) -> int:
    """Vertices of the solid that feel the field: one side of a compact 2D mesh, one face of a 3D one (guess)."""
    n = max(int(mesh.n_nodes), 1)
    return int(math.sqrt(n)) + 1 if mesh.kind != TETRAHEDRON_MESH else int(n ** (2.0 / 3.0)) + 1


def _memory(values, n_selected_cells, mesh, context):
    """Host items: the gap mesh maps, and in the modal / driven studies the dense K_e block and the field factor."""
    dimensions = 3 if mesh.kind == TETRAHEDRON_MESH else 2
    nodes = int(mesh.n_nodes)
    fields = 40 * dimensions ** 2 * FLOAT64_BYTES * nodes
    factor = mesh_superlu_bytes(mesh, 1, nodes, lagrange_entries_per_dof(mesh, 1) * nodes)   # scalar, one component
    items = [('electrostatic transducer: gap mesh motion factors (host, counted fill)', dimensions * factor),
             ('electrostatic transducer: element fields and vertex forces', fields)]
    if context.spec.study.type in (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY):
        order = element_order(context.physics_spec.settings if isinstance(context.physics_spec.settings, dict) else {})
        dofs = min(dimensions * _surface_nodes(mesh) * (1 if order == 1 else 2 ** (dimensions - 1)), MAX_FORCE_DOFS)
        items += [('electrostatic transducer: dense electrostatic stiffness', 3 * FLOAT64_BYTES * dofs ** 2),
                  ('electrostatic transducer: field factor (host, counted fill)', factor)]
    return MemoryEstimate.from_items(host_items=tuple(items))


def with_transducer_time(estimate, fem_kind, dimensions):
    """time_estimate of a solid type: `estimate` + with an enabled electrostatic_transducer the field solves of its
    equilibria (one factorisation of the potential each; counts are guesses)."""
    def time_estimate(settings_values, mesh, context):
        base = estimate(settings_values, mesh, context)
        if mesh.kind != fem_kind or not any(feature.enabled and feature.type == TRANSDUCER
                                            for feature in context.physics_spec.features):
            return base
        study = background_context(context, context.physics_spec).study.type
        scheme = settings_values.get('time_integration', 'quasi_static')
        solves = _FIELD_ITERATIONS * _BIAS_POINTS
        if study == ELECTROSTATIC_PULL_IN_STUDY:
            solves = _FIELD_ITERATIONS * (float(context.count('equilibria', 12) or 12) + _BIAS_POINTS)
        elif study == TIME_DEPENDENT_STUDY and scheme != 'quasi_static':
            steps = float(context.count('step_duration', 0.0) or 0.0) / float(settings_values.get('time_step') or 1e-6)
            solves += _STEP_ITERATIONS * steps
        nodes = float(mesh.n_nodes)
        return te.combine((base, context.solver_work(
            'linear', unknowns=nodes, nnz=(15.0 if dimensions == 3 else 7.0) * nodes, value_bytes=FLOAT64_BYTES,
            dimensions=dimensions, solves=2.0 * solves, factorizations=float(solves))))
    return time_estimate


def electrostatic_transducer_feature(grids):
    """The electrostatic_transducer FeatureType on `grids` (the FEM meshes of the type)."""
    return FeatureType(
        TRANSDUCER, 'Electrostatic transducer', 'monitor', None, params=_PARAMS, result_kind='xy', grids=tuple(grids),
        summary='Lets the field of a biased electrode pull on this solid, for MEMS switches and resonators: pull-in '
                'and release voltage, softened resonances, electrical response and motion in time.',
        description=_DESCRIPTION, apply=_apply, result=_result, validate=_validate, memory_estimate=_memory,
        memory_estimate_context=True)

