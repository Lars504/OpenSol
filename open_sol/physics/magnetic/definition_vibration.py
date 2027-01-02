"""Model-layer definition of the 'magnetostrictive_vibration' physics type (solver_vibration.
MagnetostrictiveVibrationPhysics: small vibrations of a magnetostrictive structure about a static magnetic bias, one
monolithic (u, A) system on 2D triangle meshes, planar plane strain or axisymmetric): settings, features, validation,
estimates and the self-test loader. Registered by definition.register (magnetic)."""
import math

import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.harmonic_probe import harmonic_probe_result, phasor_series
from ...core.memory_estimate import COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, DISCRETIZATION_PARAM, DISCRETIZATION_SETTING,
                                         MAGNETIC_AC_LINEAR_ROLE, element_order, geometry_param, is_axisymmetric,
                                         mirror_feature_issues, optional_material_param, reports_model_checks,
                                         selected_material_data, validate_points_inside,
                                         face_conflicts, held_face_issues)
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, FeatureType, Issue,
                             Param, PhysicsType, feature_path)
from ...solvers.direct_estimates import mesh_superlu_bytes
from ..mechanics.definition_beam import resonance_table_feature
from ..mechanics.definition_common import DENSITY_PARAM, LOSS_PROPERTIES
from ..mechanics.definition_unset import VIBRATION_UNSET_VALUES
from ..mechanics.material_params import POISSON_RATIO_PARAM, YOUNGS_MODULUS_PARAM
from .definition_ac import MAGNETIC_AC_MATERIAL_PROPERTIES
from .definition_curie import IGNORED_CURIE
from .definition_magnetostatics import MAGNETOSTATICS_MATERIAL_PROPERTIES
from .definition_magnets import IGNORED_MAGNET_LAW_NO_REMANENCE, library_curve_note
from .materials import BH_CURVE_PROPERTY, SATURATION_ARRAY, USE_LIBRARY_CURVE_PROPERTY
from .solver_vibration import FIELD_INFOS, MATERIAL_SCHEMA, PROBE_QUANTITIES, TYPE_NAME
from .vibration_common import COIL_DRIVES, MAGNETOSTRICTION_ARRAYS, TONES

_OUTER_FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')
_ENTRIES_PER_NODE = {1: 3 * 3 * 7, 2: 3 * 3 * 19}   # (u_x, u_y, A) x 3 x neighbouring Lagrange dofs (P1 / P2)
_PYTHON_CALLS = 200
_MECHANICAL_HOLDS = ('fixed', 'roller', 'symmetry')

VIBRATION_SETTINGS = (
    geometry_param('plane strain solid, A_z of currents along z, totals per depth `thickness`',
                   'u = (u_r, u_z) with the hoop strain u_r / r, A_phi of currents circling the axis, whole rings '
                   '(2 pi r weights); cubic magnetostriction refused unless '
                   'model_check is overridden',
                   'the solid is in plane strain and currents flow out of the drawing.',
                   'Currents circle the axis.',
                   axis_text='u_r = 0 and A_phi = 0 held there; a face feature on x_lo is a validation error'),
    DISCRETIZATION_PARAM,
    Param('thickness', 'float', 1.0, label='Thickness (planar)', unit='m', min=0.0, min_exclusive=True,
          help='Planar depth multiplying every integral (coil linkage, impedance, energy); ignored axisymmetric.',
          tip='Depth of the planar model; impedances and voltages scale with it.'),
    Param('frequency', 'float', 0.0, label='Small-signal frequency', unit='Hz', min=0.0,
          help='Stationary study: after the bias, the first-order response to the small-signal drives at this '
               'frequency (0: the bias alone). frequency_response sweeps its own frequencies.',
          tip='Frequency of the small vibration solved after the bias in a stationary study; 0 solves only the '
              'bias.'),
    Param('target_frequency', 'float', 0.0, label='Eigenfrequency target', unit='Hz', min=0.0,
          help='Eigenfrequency study: the coupled modes nearest this frequency (shift-invert shift; 0: the lowest).',
          tip='The eigenfrequency study finds the modes closest to this frequency.'),
    Param('rayleigh_alpha', 'float', 0.0, label='Rayleigh alpha', unit='1/s', min=0.0,
          help='Mass-proportional damping: inertia -omega^2 rho M becomes (-omega^2 + j omega alpha) rho M.',
          tip='Damping proportional to the mass.'),
    Param('rayleigh_beta', 'float', 0.0, label='Rayleigh beta', unit='s', min=0.0,
          help='Stiffness-proportional damping of the ELASTIC stiffness: (1 + j omega beta) (the magnetic and '
               'coupling parts stay lossless).',
          tip='Damping proportional to the elastic stiffness.'),
    Param('nonlinear_tolerance', 'float', 1e-10, label='Bias tolerance', unit='1', min=0.0, min_exclusive=True,
          help='Bias Newton loop: converged when the displacement and potential parts of the step are each <= this '
               'x their state, or the diagonally scaled residual <= this x its first value.',
          tip='Relative accuracy of the static bias solve.'),
    Param('nonlinear_max_iterations', 'int', 30, label='Bias iterations', unit='1', min=1,
          help='Most Newton iterations of the bias solve (not converged: refused; with '
               "solver_defaults.model_check 'warning' the last iterate is the bias).",
          tip='Most iterations of the bias solve.'),
    Param('blocked_impedance', 'bool', True, label='Blocked impedance',
          help='Also solve each frequency with u held at 0 (one more factorisation): impedance_blocked and '
               'motional_impedance = impedance - impedance_blocked in the coil results (else NaN).',
          tip='Compute the blocked (clamped) coil impedance and the motional part.'),
)

TONE_PARAM = Param('tone', 'choice', 'all', label='Tone', choices=TONES,
                   choice_labels=(('all', 'Every solve'), ('tone_1', 'Mixing tone 1'), ('tone_2', 'Mixing tone 2')),
                   help="Which small-signal solve this drive belongs to: 'all' drives every first-order solve "
                        "(frequency, frequency_response and both mixing tones); 'tone_1' / 'tone_2' only that tone of "
                        'two_tone_mixing (and the plain small-signal solves too). A voltage-driven coil stays closed '
                        'through its resistance in the solves of another tone.',
                   tip='Which mixing tone the small-signal part drives.')
PHASE_PARAM = Param('phase', 'float', 0.0, label='Phase', unit='deg',
                    help='Phase of the small-signal phasor (exp(+j omega t)).', tip='Phase of the small signal.')
# public: the bias current and small-signal drive of a coil, shared with magnetostrictive_vibration_3d
COIL_DRIVE_PARAMS = (
    Param('current_bias', 'float', 0.0, label='DC bias current', unit='A',
          help='Static current of the bias state.', tip='DC current that sets the bias.'),
    Param('drive', 'choice', 'current', label='Small-signal drive', choices=COIL_DRIVES,
          choice_labels=(('current', 'Current'), ('voltage', 'Voltage')),
          help="'current': the small-signal current is given; 'voltage': a source voltage behind "
               'the series resistance, V = R I + j omega (flux linkage), the solve finds I '
               '(several such coils couple). The DC bias is a current either way.',
          tip='Whether the small AC part of the coil is given as a current or as a voltage.'),
    Param('current', 'float', 0.0, label='Small-signal current', unit='A',
          visible_if=(('drive', ('current',)),),
          help='Amplitude of the small-signal current phasor (0: the coil is an open-circuit '
               'pick-up: its voltage is the response).',
          tip='Amplitude of the AC current.'),
    Param('voltage', 'float', 0.0, label='Small-signal voltage', unit='V',
          visible_if=(('drive', ('voltage',)),),
          help='Amplitude of the source voltage phasor of the unfolded coil (a mirrored coil: both '
               'halves in series). 0: the coil is closed through its resistance and carries the '
               'current the vibration induces.',
          tip='Amplitude of the AC voltage applied to the coil and its series resistance.'),
    Param('resistance', 'float', 0.0, label='Series resistance', unit='Ohm', min=0.0,
          visible_if=(('drive', ('voltage',)),),
          help='Winding plus source resistance of the unfolded coil, in series with the source '
               'voltage; not part of the reported impedance. 0: an ideal source on a lossless '
               'winding (refused when the coil has no flux linkage of its own).',
          tip='Resistance of the winding and the source together.'),
)
_LAMBDA_TIP = 'Typical: Terfenol-D about 1e-3, Galfenol 2e-4, nickel -3.3e-5, iron -7e-6.'
VIBRATION_MATERIAL_PROPERTIES = (
    YOUNGS_MODULUS_PARAM, POISSON_RATIO_PARAM, DENSITY_PARAM, LOSS_PROPERTIES[0],
    *(param for param in MAGNETOSTATICS_MATERIAL_PROPERTIES
      if param.name in ('mu_dc', 'mu_dc_xx', 'mu_dc_yy', SATURATION_ARRAY, USE_LIBRARY_CURVE_PROPERTY)),
    *(param for param in MAGNETIC_AC_MATERIAL_PROPERTIES if param.name in ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy')),
    optional_material_param('magnetostriction', 'Saturation magnetostriction', '1', ('magnetostriction',),
                            help_text='lambda_s of an isotropic magnetostrictive material (magnetostrictive_vibration: '
                                      'the magneto-elastic law of magnetoelastic_law.py with the tanh saturation '
                                      'curve, mu_dc the initial permeability, saturation_polarization J_s > 0 '
                                      'required). 0 / unset: a linear non-magnetostrictive material.',
                            tip=f'Strain along the magnetisation at saturation. {_LAMBDA_TIP}'),
    optional_material_param('lambda_100', 'Magnetostriction lambda_100', '1', ('lambda_100',),
                            help_text='Cubic magnetostriction along <100> (crystal axes = model axes; axisymmetric: '
                                      'refused, overridden they follow r, z, phi); with lambda_111, instead of '
                                      'magnetostriction.',
                            tip='Cubic crystal magnetostriction along a cube edge.'),
    optional_material_param('lambda_111', 'Magnetostriction lambda_111', '1', ('lambda_111',),
                            help_text='Cubic magnetostriction along <111> (with lambda_100).',
                            tip='Cubic crystal magnetostriction along a cube diagonal.'),
)


# ---- feature callbacks ----
def _face_edges(ctx, selection) -> dict:
    return {face: ctx.boundary_edges([face]) for face in selection.outer_faces}


def _all_edges(ctx, selection):
    return ctx.boundary_edges(selection.entities)


def _phase(values):
    return float(values['phase'])


def _apply_coil(ctx, solver, feature_spec, values, selection):
    mask = np.asarray(to_host(ctx.domain_mask(selection.entities)), dtype=bool).reshape(-1)
    return solver.add_coil(feature_spec.name, mask, values['turns'], values['current_bias'], values['current'],
                           _phase(values), values['tone'], drive=values['drive'], voltage=values['voltage'],
                           resistance=values['resistance'])


def vibration_coil_result(session, solver, coil, feature_spec, options):
    result = harmonic_probe_result(coil.record)
    impedance = np.asarray(result['series']['impedance_re']) + 1j * np.asarray(result['series']['impedance_im'])
    with np.errstate(divide='ignore', invalid='ignore'):
        phasor_series('admittance', np.where(impedance != 0.0, 1.0 / impedance, np.nan), 'S', result['series'],
                      result['series_units'])
    result.update({'bias_flux_linkage': coil.bias_flux_linkage, 'mirror_factor': coil.mirror_factor,
                   'turns': coil.turns})
    if coil.current_record is None:
        result.update({'current_abs': abs(coil.current),
                       'current_phase': math.atan2(coil.current.imag, coil.current.real)})
        return result
    _, currents = coil.current_record.recorded()   # voltage-driven: the current is a result per frequency
    phasor_series('current', currents['current'], coil.current_record.unit, result['series'], result['series_units'])
    result.update({'voltage_abs': abs(coil.voltage), 'voltage_phase': math.atan2(coil.voltage.imag, coil.voltage.real),
                   'resistance': coil.resistance})
    return result


def _is_voltage_driven(feature_spec) -> bool:
    return (feature_spec.type == 'vibration_coil' and isinstance(feature_spec.params, dict)
            and feature_spec.params.get('drive') == 'voltage')


def open_coil_issues(vctx, physics_spec, feature_spec, values):
    """Both types: the eigenfrequency study leaves the loop of a voltage-driven coil open (warning)."""
    if vctx.study_type != EIGENFREQUENCY_STUDY or not _is_voltage_driven(feature_spec):
        return []
    return [Issue('warning', feature_path(physics_spec, feature_spec),
                  f"vibration_coil '{feature_spec.name}' is voltage-driven: an {EIGENFREQUENCY_STUDY} study computes "
                  'the undamped modes with every coil open (its DC bias current still acts). Closed through its source '
                  'and resistance the coil damps the modes and, at a low resistance, shifts them towards constant flux '
                  'linkage: run a frequency_response for the resonances of the closed coil')]


def _apply_insulation(ctx, solver, feature_spec, values, selection):
    solver.add_magnetic_insulation(_all_edges(ctx, selection))


def _apply_potential(ctx, solver, feature_spec, values, selection):
    solver.add_magnetic_potential(_all_edges(ctx, selection), values['potential_bias'], values['potential'],
                                  _phase(values), values['tone'])


def _apply_magnetic_field(ctx, solver, feature_spec, values, selection):
    for face, edges in _face_edges(ctx, selection).items():
        solver.add_magnetic_field(face, edges, (values['H_x_bias'], values['H_y_bias']), (values['H_x'], values['H_y']),
                                  _phase(values), values['tone'])


def _apply_fixed(ctx, solver, feature_spec, values, selection):
    solver.add_fixed(_all_edges(ctx, selection))


def _apply_roller(ctx, solver, feature_spec, values, selection):
    for face, edges in _face_edges(ctx, selection).items():
        solver.add_roller(face, edges)


def _apply_symmetry(ctx, solver, feature_spec, values, selection):
    for face, edges in _face_edges(ctx, selection).items():
        solver.add_symmetry(face, edges)


def _apply_boundary_load(ctx, solver, feature_spec, values, selection):
    solver.add_boundary_load(_all_edges(ctx, selection), (values['t_x_bias'], values['t_y_bias']),
                             (values['t_x'], values['t_y']), _phase(values), values['tone'])


def _point_node(ctx, feature_spec, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"{feature_spec.type} '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    return ctx.point_node(selection.objects[0])


def _apply_probe(ctx, solver, feature_spec, values, selection):
    return solver.add_probe(feature_spec.name, _point_node(ctx, feature_spec, selection), values['quantity'])


def _probe_result(session, solver, probe, feature_spec, options):
    return harmonic_probe_result(probe.record)


def _apply_bias_probe(ctx, solver, feature_spec, values, selection):
    return solver.add_bias_probe(feature_spec.name, _point_node(ctx, feature_spec, selection))


_BIAS_UNITS = {'u_x': 'm', 'u_y': 'm', 'A': 'T m', 'B_x': 'T', 'B_y': 'T'}


def _bias_probe_result(session, solver, probe, feature_spec, options):
    values = solver.bias_values(probe.node)
    rows = [[name, values[name], unit] for name, unit in _BIAS_UNITS.items()]
    return {'kind': 'table', 'columns': ['quantity', 'value', 'unit'], 'units': ['', '', ''], 'rows': rows, **values}


def _apply_mixing(ctx, solver, feature_spec, values, selection):
    return solver.add_mixing(feature_spec.name, _point_node(ctx, feature_spec, selection), values['frequency_1'],
                             values['frequency_2'])


def _mixing_result(session, solver, mixing, feature_spec, options):
    if mixing.rows is None:
        raise ValueError(f"two_tone_mixing '{feature_spec.name}': not solved yet (run a stationary study)")
    columns, units = solver.mixing_columns()
    return {'kind': 'table', 'columns': columns, 'units': units, 'rows': [list(row) for row in mixing.rows],
            'frequency_1': mixing.frequency_1, 'frequency_2': mixing.frequency_2}


def _validate_outer_faces(vctx, physics_spec, feature_spec, values):
    if vctx.objects(feature_spec.selection):
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"{feature_spec.type} '{feature_spec.name}' acts on outer faces only, not on object outlines")]
    return []


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    return _validate_outer_faces(vctx, physics_spec, feature_spec, values) + mirror_feature_issues(
        vctx, physics_spec, feature_spec, VIBRATION_SETTINGS)


def _validate_mixing(vctx, physics_spec, feature_spec, values):
    return validate_points_inside(vctx, physics_spec, feature_spec, values)


def small_signal_params(names_units, what):
    """(bias, amplitude) Params of named components: '<name>_bias' and '<name>'."""
    params = []
    for name, unit, label in names_units:
        params.append(Param(f'{name}_bias', 'float', 0.0, label=f'{label} (bias)', unit=unit,
                            help=f'Static {what} of the bias state.', tip=f'Static part of the {label.lower()}.'))
    for name, unit, label in names_units:
        params.append(Param(name, 'float', 0.0, label=f'{label} (small signal)', unit=unit,
                            help=f'Amplitude of the small-signal {what} (phasor with `phase`).',
                            tip=f'Amplitude of the small-signal {label.lower()}.'))
    return tuple(params)


def two_tone_mixing_feature(apply, quantities, grids) -> FeatureType:
    """two_tone_mixing of both vibration types: `quantities` = text of the table quantities at the point."""
    return FeatureType(
        'two_tone_mixing', 'Two-tone mixing', 'monitor', 'point', object_kinds=('point',), max_entities=1,
        params=(Param('frequency_1', 'float', 1e3, label='Tone 1 frequency', unit='Hz', min=0.0, min_exclusive=True,
                      help="Frequency of the 'all' + 'tone_1' drives.", tip='Frequency of the first tone.'),
                Param('frequency_2', 'float', 1.1e3, label='Tone 2 frequency', unit='Hz', min=0.0, min_exclusive=True,
                      help="Frequency of the 'all' + 'tone_2' drives.", tip='Frequency of the second tone.')),
        result_kind='table', summary='Second-order mixing products of two small-signal tones.',
        description='Stationary study, after the bias: the first-order states x1 (f1) and x2 (f2), then the '
                    'second-order products of the material law (third derivative of its energy) solved on '
                    "the same linear operator: sum f1 + f2 (source 1/2 R''[x1, x2]), difference |f1 - f2| "
                    "(1/2 R''[x1, x2*]), harmonics 2 f1, 2 f2 (1/4 R''[xk, xk]) and dc (1/4 sum R''[xk, xk*]). "
                    "Result 'table' rows tone_1, tone_2, sum, difference, harmonic_1, harmonic_2, dc; columns "
                    f'product, frequency, {quantities} _re / _im at the point and per coil its induced '
                    'voltage voltage_<coil>. A current-driven coil carries no product current (its voltage is '
                    'the open-circuit one); a voltage-driven coil is closed through its resistance at the '
                    'products, with the current current_<coil> in extra columns (0 at dc). Only '
                    'the material nonlinearity: no geometric nonlinearity, no Maxwell stress in air.',
        apply=apply, result=_mixing_result, validate=_validate_mixing, grids=grids,
        result_studies=(STATIONARY_STUDY,))


_FEATURES = (
    FeatureType('vibration_coil', 'Coil', 'source', 'domain', result_kind='xy',
                params=(Param('turns', 'float', 1.0, label='Turns', unit='1', min=0.0, min_exclusive=True,
                              help='Stranded turns of the drawn coil section (uniform J = N I / area); a coil reaching '
                                   'a mirror plane adds its image in series (mirror_factor).',
                              tip='Number of turns in the drawn coil cross-section.'),
                        *COIL_DRIVE_PARAMS, PHASE_PARAM, TONE_PARAM),
                summary='A stranded coil with a DC bias current and a small AC part driven by a current or a voltage.',
                description="Result 'xy' versus frequency: impedance (induced voltage / I of the unfolded coil, "
                            'without any resistance), impedance_blocked (u held at 0 at the same coil currents, '
                            'setting blocked_impedance), motional_impedance (their difference) and admittance = 1 / '
                            'impedance, each _re / _im / _abs / _phase [Ohm, S], defined alike for both drives: a '
                            'voltage source sees resistance + impedance. Voltage-driven also the solved current '
                            '(series current_re / _im / _abs / _phase [A]). Extras bias_flux_linkage [Wb; '
                            'planar per thickness included], mirror_factor, turns and the given drive: current_abs, '
                            'current_phase or voltage_abs, voltage_phase, resistance. Impedances are NaN for a coil '
                            'whose own drive is 0.',
                apply=_apply_coil, result=vibration_coil_result, validate=open_coil_issues, grids=(TRIANGLE_MESH,)),
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary',
                summary='Holds A = 0 (no flux crosses the boundary).',
                description='A = 0 on the selected edges (bias and small signal).',
                apply=_apply_insulation, grids=(TRIANGLE_MESH,)),
    FeatureType('magnetic_potential', 'Magnetic potential', 'boundary_condition', 'boundary',
                params=small_signal_params((('potential', 'T*m', 'Potential A'),), 'potential A (planar A_z [Wb/m], '
                                           'axisymmetric A_phi [T m])') + (PHASE_PARAM, TONE_PARAM),
                summary='Holds A at a given value (a flux between two such faces).',
                description='A = potential_bias + Re(potential e^{j phase} e^{j omega t}) on the selected edges: two '
                            'faces at different A carry the flux per depth A_1 - A_2 between them (axisymmetric: '
                            'flux 2 pi r A_phi through the circle of radius r).',
                apply=_apply_potential, grids=(TRIANGLE_MESH,)),
    FeatureType('magnetic_field', 'Applied magnetic field', 'boundary_condition', 'boundary', allow_interior=False,
                params=small_signal_params((('H_x', 'A/m', 'H x'), ('H_y', 'A/m', 'H y')), 'tangential field H')
                + (PHASE_PARAM, TONE_PARAM),
                summary='Applies a tangential magnetic field on an outer face.',
                description='Natural load n x H = n x H_applied on the selected outer faces (only the tangential '
                            'component acts); not on a mirror plane.',
                apply=_apply_magnetic_field, validate=_validate_outer_faces, grids=(TRIANGLE_MESH,)),
    FeatureType('fixed', 'Fixed', 'boundary_condition', 'boundary',
                summary='Holds the solid in place (u = 0).', description='u = 0 on the selected edges.',
                apply=_apply_fixed, grids=(TRIANGLE_MESH,)),
    FeatureType('roller', 'Roller', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Holds the normal displacement of an outer face (it slides along it).',
                description='u_n = 0 on the selected outer faces (u_x on x faces, u_y on y faces); the magnetic '
                            'face stays natural.',
                apply=_apply_roller, validate=_validate_outer_faces, grids=(TRIANGLE_MESH,)),
    FeatureType('symmetry', 'Symmetry', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Makes the selected outer faces mirror planes of the model.',
                description='u_n = 0 and n x H = 0 (A even): a model mirror plane; coils reaching it add their '
                            'image in series, the bias energy doubles.',
                apply=_apply_symmetry, validate=_validate_symmetry, grids=(TRIANGLE_MESH,)),
    FeatureType('boundary_load', 'Boundary load', 'boundary_condition', 'boundary',
                params=small_signal_params((('t_x', 'Pa', 'Traction x'), ('t_y', 'Pa', 'Traction y')), 'traction')
                + (PHASE_PARAM, TONE_PARAM),
                summary='Applies a static and a small-signal force per area on edges of the solid.',
                description='Traction t (x, y; axisymmetric r, z) [Pa] on the selected edges.',
                apply=_apply_boundary_load, grids=(TRIANGLE_MESH,)),
    FeatureType('vibration_probe', 'Vibration probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('quantity', 'choice', 'u_y', label='Quantity', choices=PROBE_QUANTITIES,
                              help='Small-signal phasor at the point node: u, velocity j omega u, B (mean over the '
                                   'elements at the node) or A.',
                              tip='Which small-signal quantity to record.'),),
                result_kind='xy', summary='Records a small-signal phasor at a point versus frequency.',
                description="Result 'xy' versus frequency: <quantity>_re / _im / _abs / _phase.",
                apply=_apply_probe, result=_probe_result, validate=validate_points_inside, grids=(TRIANGLE_MESH,)),
    FeatureType('bias_probe', 'Bias probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='table', summary='Reports the static bias at a point.',
                description="Result 'table' [quantity, value, unit] of u_x, u_y, A, B_x, B_y of the bias (extras by "
                            'name).',
                apply=_apply_bias_probe, result=_bias_probe_result, validate=validate_points_inside,
                grids=(TRIANGLE_MESH,)),
    two_tone_mixing_feature(_apply_mixing, 'u_x, u_y, B_x, B_y', (TRIANGLE_MESH,)),
    resonance_table_feature((TRIANGLE_MESH,)),
)


# ---- validation ----
def ignored_curve_issues(vctx, physics_spec, type_name) -> list:
    """Warning per selected material with a B-H table (both vibration types: a library table reaches every magnetic
    type), reported once per model."""
    if not reports_model_checks(vctx, physics_spec, type_name):
        return []
    return [Issue('warning', ('material', material.name),
                  f"material '{material.name}' has a {BH_CURVE_PROPERTY}, which {type_name} '{physics_spec.name}' "
                  f'ignores: its magnetisation is the tanh law of {SATURATION_ARRAY} with mu_dc the initial '
                  f'permeability{library_curve_note(material, properties)}')
            for material, properties, _ in selected_material_data(vctx.spec)
            if properties.get(BH_CURVE_PROPERTY) is not None]


def _validate(vctx, physics_spec, settings_values):
    path = ('physics', physics_spec.name)
    issues = []
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    issues.extend(held_face_issues(vctx, physics_spec, ('fixed',), ('boundary_load',), 'the displacement'))
    # of two tones too: a second hold of A clears the first one's small signal (solver_vibration._hold)
    issues.extend(face_conflicts(vctx, physics_spec, ('magnetic_insulation', 'magnetic_potential'), path,
                                 holds=lambda feature: True))
    issues.extend(held_face_issues(vctx, physics_spec, ('magnetic_insulation', 'magnetic_potential'),
                                   ('magnetic_field',), 'the vector potential'))
    if not any(feature.type in _MECHANICAL_HOLDS for feature in enabled):
        issues.append(Issue('error', path, 'no fixed, roller or symmetry feature: the solid can move as a rigid body '
                                           '(a singular stiffness)'))
    if settings_values and is_axisymmetric(settings_values):
        for feature in enabled:
            if feature.type in ('magnetic_field', 'roller', 'symmetry', 'fixed', 'magnetic_insulation',
                                'magnetic_potential', 'boundary_load') and 'x_lo' in feature.selection:
                issues.append(Issue('error', feature_path(physics_spec, feature),
                                    f"{feature.type} '{feature.name}' on x_lo: in an axisymmetric model x_lo is the "
                                    'axis (u_r = 0 and A_phi = 0 are held there already)'))
    if vctx.study_type not in (STATIONARY_STUDY, FREQUENCY_RESPONSE_STUDY, EIGENFREQUENCY_STUDY):
        issues.append(Issue('error', path, f'{TYPE_NAME} runs stationary, frequency_response and eigenfrequency '
                                           f'studies, not {vctx.study_type}'))
    issues.extend(ignored_curve_issues(vctx, physics_spec, TYPE_NAME))
    return issues


# ---- factory ----
def _create(ctx, physics_spec, values):
    from .solver_vibration import MagnetostrictiveVibrationPhysics   # lazy: no solver code at definition import time
    solver = MagnetostrictiveVibrationPhysics(
        ctx.domain, axisymmetric=is_axisymmetric(values), discretization=values[DISCRETIZATION_SETTING],
        thickness=values['thickness'], frequency=values['frequency'], target_frequency=values['target_frequency'],
        rayleigh_alpha=values['rayleigh_alpha'], rayleigh_beta=values['rayleigh_beta'],
        nonlinear_tolerance=values['nonlinear_tolerance'],
        nonlinear_max_iterations=values['nonlinear_max_iterations'], blocked_impedance=values['blocked_impedance'],
        linear_solver=ctx.solvers(physics_spec.name)['linear'])
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))   # before the coils: their image factors
    return solver


# ---- estimates ----
def _unknowns(settings_values, mesh) -> int:
    order = element_order(settings_values)
    scalar = int(mesh.n_nodes) + (int(getattr(mesh, 'n_edges', 3 * int(mesh.n_nodes))) if order == 2 else 0)
    return 3 * scalar


def _voltage_driven_coils(context) -> int:
    return sum(feature.enabled and _is_voltage_driven(feature) for feature in context.physics_spec.features)


def _memory_estimate(settings_values, mesh, context):
    """Host: six operator parts + the summed operator (CSR), the complex LU (a second one with blocked_impedance)."""
    order = element_order(settings_values)
    unknowns = _unknowns(settings_values, mesh)
    entries = _ENTRIES_PER_NODE[order] * unknowns // 3
    factors = 2 if settings_values.get('blocked_impedance', True) else 1
    columns = _voltage_driven_coils(context)
    solves = 3 * (1 + columns) * COMPLEX128_BYTES * unknowns if columns else 0   # block, its solver copy, solutions
    items = (('magnetostrictive_vibration: operator parts and sums (host CSR)',
              9 * COMPLEX128_CSR_ENTRY_BYTES * entries),
             ('magnetostrictive_vibration: LU factors (host, counted fill)', factors * mesh_superlu_bytes(
                 mesh, order, unknowns, entries, components=3, complex_values=True)),
             *((('magnetostrictive_vibration: voltage-driven coil solves (host)', solves),) if solves else ()))
    return MemoryEstimate.from_items(host_items=items)


def _time_estimate(settings_values, mesh, context):
    """Assembly, the bias Newton (a few real LUs), per frequency one or two complex LUs and solves (one more
    right-hand side per voltage-driven coil)."""
    unknowns = _unknowns(settings_values, mesh)
    order = element_order(settings_values)
    items = (te.TimeItem('magnetostrictive_vibration: assembly', 'setup', 1.0, 'guess',
                         (te.HostStream(60 * COMPLEX128_CSR_ENTRY_BYTES * _ENTRIES_PER_NODE[order] * unknowns // 3),
                          te.PythonCalls(_PYTHON_CALLS))),
             te.TimeItem('magnetostrictive_vibration: bias and small-signal LUs', 'solve', 3.0, 'guess',
                         (te.HostLU(unknowns, dimensions=2, complex=True, scale=3.0),
                          te.HostSolve(unknowns, dimensions=2, complex=True, rhs=1 + _voltage_driven_coils(context),
                                       scale=3.0))))
    return te.TimeEstimate(items)


def _scalar_outputs(settings_values, physics_spec):
    return ('bias_energy',)


MAGNETOSTRICTIVE_VIBRATION = PhysicsType(
    name=TYPE_NAME,
    label='Magnetostrictive vibration (2D)',
    default_instance_name='magnetostrictive',
    group='electrical',
    spaces_2d=('planar', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    summary='Small vibrations of a magnetostrictive part about a DC magnetic bias: response, coil impedance with its '
            'motional part, bias-dependent resonances (Delta-E effect) and two-tone mixing.',
    description='One monolithic system of the displacement u and the magnetic vector potential A on a triangle mesh '
                '(planar plane strain or axisymmetric, P1 / P2), coupled through one magneto-elastic energy '
                '(magnetoelastic_law.py: isotropic or cubic magnetostriction with tanh saturation and the Villari '
                'effect; linear materials where magnetostriction is 0). Stationary: Newton on the static coupled '
                'bias (DC coil currents, applied fields, potentials, tractions), then (frequency > 0) the linearised '
                'response at frequency with eddy currents j omega sigma A, inertia, the mechanical loss factor and '
                'Rayleigh damping, and two_tone_mixing products. frequency_response: one coupled solve per '
                'frequency (coil impedance, blocked and motional impedance, probes). eigenfrequency: the undamped '
                'coupled modes about the bias without eddy currents, every coil open (the magnetic dofs condensed '
                'exactly). Coils take a DC bias current and a small-signal current or voltage. Not here: geometric '
                'nonlinearity, Maxwell stress in air, magnetic hysteresis; 3D: magnetostrictive_vibration_3d.',
    settings=VIBRATION_SETTINGS,
    features=_FEATURES,
    material_properties=VIBRATION_MATERIAL_PROPERTIES,
    unset_values=VIBRATION_UNSET_VALUES,
    ignored_material_properties={**IGNORED_MAGNET_LAW_NO_REMANENCE, **IGNORED_CURIE},
    material_schema=dict(MATERIAL_SCHEMA),
    optional_material_schema={name: (0.0, (name,)) for name in (SATURATION_ARRAY, *MAGNETOSTRICTION_ARRAYS)},
    output_fields=tuple(FIELD_INFOS.values()),
    supported_studies=(STATIONARY_STUDY, FREQUENCY_RESPONSE_STUDY, EIGENFREQUENCY_STUDY),
    default_study={'type': STATIONARY_STUDY},
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help='bias_energy [J; planar per thickness included, x mirror images]: int psi dV of the bias.',
    dimensions=(2,),
    solver_roles={'linear': MAGNETIC_AC_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host numpy / scipy on both
    grids=(TRIANGLE_MESH,),
)


def _selftest_cases():
    from .selftests_vibration import VIBRATION_CASES
    return VIBRATION_CASES


def register(registry):
    """The magnetostrictive_vibration type and its self-test loader."""
    registry.register_physics(MAGNETOSTRICTIVE_VIBRATION)
    registry.register_selftests(_selftest_cases)
