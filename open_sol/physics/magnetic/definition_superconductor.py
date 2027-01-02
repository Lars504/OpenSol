"""Model-layer vocabulary of the 'superconductor' feature (superconductor.py: the E-J power law), shared by
magnetic_fields_transient, magnetic_fields_h_transient and magnetic_fields_h_transient_3d: its Params, how their
expressions and tables become a SuperconductorRegion (law_arguments), its validation and its scalars, and the warning of
a constant J_c in a superconductor that heats up (TemperatureWatch, for the loss couplings). Imports no cupy."""
import numpy as np

from ...core.backend import to_host
from ...core.model_check import model_check_of
from ...model.expressions import Expression
from ...model.schema import FIELD_COORDINATE_NAMES, FeatureType, Issue, Param, feature_path
from ...model.varied_values import stays_idle
from .superconductor import (REGULARISATION, SUPERCONDUCTOR_FEATURE, SUPERCONDUCTOR_SCALAR_KEYS,
                             CriticalCurrentTable, ElementNames, ElementValue, EllipticKim, table_problem)

KIM, ELLIPTIC_KIM, TABLE = 'kim', 'elliptic_kim', 'table'   # field_dependence
ISOLATED, JOINED = 'isolated', 'joined'                      # piece_connection
OWN_FIELDS = ('B_x', 'B_y', 'B_z', 'B_abs')   # own state fields the law may read: the element-mean B of the step start
TEMPERATURE_RISE_WARNING = 1.0                # [K] TemperatureWatch: a rise J_c no longer may ignore unsaid
_LAW_VALUES = ('critical_current_density', 'power_index', 'normal_resistivity')
_VALUE_TEXT = (
    ' A number, or an expression of x, y (z in 3D models), t, B_x, B_y (B_z in 3D), B_abs [T] of this physics and the '
    "state fields of other physics, e.g. heat_T (a heat physics called 'heat').")
_LAG_TEXT = (
    'B and the other fields are read once per step, as they were at its start (B the mean over each element): what '
    'this delay costs is of first order in the time step, like backward Euler, so halve time_step to see it. ')
LAW_DESCRIPTION = (
    ' The law: critical_current_density, power_index and normal_resistivity may change from element to element, in '
    'time, with B and with the temperature of a heat physics, and field_dependence gives J_c(B) of the isotropic Kim '
    'model, of an elliptic one (a tape: field across and along its wide face) or a table J_c(B, angle, T). '
    + _LAG_TEXT + 'normal_resistivity is the normal state or a stabiliser spread over the cross-section, in parallel '
    'at the same E (J = J_c (E / E_c)^(1/n) + E / rho_n): a current above J_c flows over into it, and where J_c <= 0 '
    '(above the critical temperature) the domain is the normal conductor E = rho_n J. J_c <= 0 without a '
    'normal_resistivity is an error. A quench: an expression of heat_T here and the loss coupling into that heat '
    'physics.')
_SUPERCONDUCTOR_DESCRIPTION = (
    'E-J power-law superconductor over the selected domains: J = J_c sign(E) (|E| / E_c)^(1/n) replaces sigma E there '
    '(A formulation: the field and current along z). Planar, each separate piece is an isolated conductor: E = '
    '-dA/dt + v with an unknown v that holds its net current at 0, plain sigma_dc material touching it included '
    '(piece_connection joins the pieces of one feature at their ends instead); a piece reaching an A = 0 face '
    '(magnetic insulation, odd plane) has its return current in the image there and gets no v. Transport '
    'currents: the H types. Axisymmetric, a '
    'piece is a closed ring and carries what is induced. Below E_0 = '
    f'{REGULARISATION:g} E_c a C1 cubic keeps dJ/dE finite (Newton). Its materials need sigma_dc = 0 '
    "(else refused; with the solver setting model_check 'warning' sigma_dc conducts in parallel); not in a "
    'coil, solid conductor, moving band or another superconductor. J(E) is integrated at a degree-4 rule. The loss int '
    'J . E dV joins eddy_energy / eddy_loss and q_eddy (so magnetic_heat hands it to a heat physics) and J_z shows the '
    'current. Scalars <feature>_loss [W] (latest step), _energy [J] (cumulative) and _cycle_loss [J]: the energy '
    'dissipated over the last whole common drive period (the AC loss per cycle; 0 before one period or without a '
    'periodic drive). Use small steps where the field front moves: J(E) is steep for large n. Planar and axisymmetric '
    '(A_phi, E_phi).')
_KIMS = (('field_dependence', (KIM, ELLIPTIC_KIM)),)
_ELLIPTIC = (('field_dependence', (ELLIPTIC_KIM,)),)
_TABLE = (('field_dependence', (TABLE,)),)
_FACE = (('field_dependence', (ELLIPTIC_KIM, TABLE)),)
_PARAMS = (
    Param('critical_current_density', 'float', 1e8, label='Critical current density', unit='A/m^2', min=0.0,
          min_exclusive=True, field_dependent=True, state_dependent=True, visible_if=_KIMS,
          help='J_c0 at B = 0 (at E = E_c). Typical: YBCO tapes 1e9 - 1e10 (77 K, self field), NbTi 1e9 - 3e9 (4.2 K, '
               '5 T), MgB2 1e8 - 1e9.' + _VALUE_TEXT + ' With the temperature, e.g. 3e10 * max(0, 1 - heat_T / '
               '92)**1.5 (a  fractional power needs the max); it may become 0 or negative with a normal_resistivity. '
               'Times the factor of kim_field, when set. With field_dependence table the table holds J_c instead.',
          tip='Current density the superconductor carries at the critical electric field: a number or an expression, '
              'for example of heat_T.'),
    Param('power_index', 'float', 25.0, label='Power-law index', unit='1', min=1.0, field_dependent=True,
          state_dependent=True,
          help='n of E = E_c (J / J_c)^n: 1 is ohmic, ~20 - 50 for HTS tapes; large n approaches the Bean critical '
               'state (steeper J(E): smaller steps).' + _VALUE_TEXT,
          tip='How sharply the resistance rises above the critical current; large values mimic an ideal '
              'superconductor.'),
    Param('critical_field', 'float', 1e-4, label='Critical electric field', unit='V/m', min=0.0, min_exclusive=True,
          help='E_c of the power law (the 1 uV/cm criterion: 1e-4 V/m).',
          tip='Electric field that defines the critical current.'),
    Param('kim_field', 'float', 0.0, label='Kim field', unit='T', min=0.0, visible_if=_KIMS,
          help='B_0 of the Kim model J_c(B) = J_c0 / (1 + |B| / B_0); 0: J_c independent of B. With field_dependence '
               'elliptic_kim: B_0 of the field across the tape face (0: no effect of that component).',
          tip='Field at which the critical current halves; 0 means no field dependence.'),
    Param('normal_resistivity', 'float', None, label='Normal-state resistivity', unit='Ohm m', min=0.0,
          min_exclusive=True, optional=True, field_dependent=True, state_dependent=True,
          help='rho_n of the normal state or a stabiliser, a parallel path for the current over the same '
               'cross-section: a stabiliser of resistivity rho_s and a share f of the drawn cross-section counts as '
               'rho_s / f. The '
               'current divides between both at the same E. Empty: the power law alone.' + _VALUE_TEXT,
          tip='Resistivity of the normal state or of a stabiliser, in parallel with the superconductor. It takes the '
              'current above the critical one.\n\nEmpty: the power law alone; then the critical current must stay '
              'above 0.'),
    Param('field_dependence', 'choice', KIM, label='Field dependence', choices=(KIM, ELLIPTIC_KIM, TABLE),
          choice_labels=((KIM, 'Kim model'), (ELLIPTIC_KIM, 'Elliptic Kim model (tape)'),
                         (TABLE, 'Table of field, angle and temperature')),
          help='kim: J_c0 / (1 + |B| / kim_field). elliptic_kim: J_c0 / (1 + sqrt((B_across / kim_field)^2 + '
               '(B_along / kim_field_along)^2))^kim_exponent with B split across and along the wide face of a tape. '
               'table: J_c interpolated in critical_current_table. J_c(B) of any other form: an expression of B_abs, '
               'B_x, B_y as '
               'critical_current_density. ' + _LAG_TEXT,
          tip='How the critical current falls in a magnetic field. A flat tape is limited by the field across its '
              'face: elliptic Kim model or a table.'),
    Param('kim_field_along', 'float', 0.0, label='Kim field along the face', unit='T', min=0.0, visible_if=_ELLIPTIC,
          help='B_0 of the field along the tape face in elliptic_kim; 0: no effect of that component. A law written as '
               'J_c0 / (1 + sqrt(k^2 B_along^2 + B_across^2) / B_0)^b has kim_field = B_0, kim_field_along = B_0 / k '
               'and kim_exponent = b.',
          tip='Field along the tape face that lowers the critical current as much as the Kim field across it. 0: no '
              'effect.'),
    Param('kim_exponent', 'float', 1.0, label='Kim exponent', unit='1', min=0.0, min_exclusive=True,
          visible_if=_ELLIPTIC, help='The exponent of elliptic_kim (1: as the Kim model).',
          tip='How fast the critical current falls at high field.'),
    Param('critical_current_table', 'table', None, label='Critical current table', optional=True, min=0.0,
          columns=(('B', 'T'), ('angle', 'deg'), ('T', 'K'), ('J_c', 'A/m^2')), visible_if=_TABLE,
          help='Rows [B, angle, T, J_c] of a full grid: every combination of its fields, angles and temperatures once, '
               'in any order, linear in between. angle: of B from the normal of the tape face, 0 = across the face, 90 '
               '= along it; angles up to 90 hold for both signs of it, angles beyond 90 up to 180 (2D only) tell the '
               'two apart (from the normal towards the direction at tape_angle; 180 is 0 again). One angle or one '
               'temperature in all rows: J_c independent of it. Outside the rows the last value is held, with a '
               'warning unless that value is 0. J_c = 0 above T_c needs a normal_resistivity.',
          tip='Measured critical current density over field, angle and temperature.\n\nEvery combination once; values '
              'in between are interpolated.'),
    Param('temperature', 'float', None, label='Temperature', unit='K', min=0.0, optional=True, field_dependent=True,
          state_dependent=True, visible_if=_TABLE,
          help='The temperature the table is read at: a number, or an expression as of critical_current_density, e.g. '
               'heat_T. Needed for a table of several temperatures.',
          tip='Temperature for the table, for example heat_T of a heat physics.'))
_PIECES = (
    Param('piece_connection', 'choice', ISOLATED, label='Separate pieces', choices=(ISOLATED, JOINED),
          choice_labels=((ISOLATED, 'Isolated from each other'), (JOINED, 'Joined at their ends')),
          help='Planar models: isolated holds the net current of every separate piece of the feature at 0 (single '
               'tapes, filaments without coupling); joined only their sum, one common voltage per length (filaments '
               'coupled at their ends, the two bars of a closed loop). One feature per group that is joined.',
          tip='Whether current may go out through one piece and back through another, joined at the ends far away.'),)
_FACE_2D = (
    Param('tape_angle', 'float', 0.0, label='Tape face angle', unit='deg', field_dependent=True, visible_if=_FACE,
          help='Direction of the wide face of the tape in the drawing plane, counted from +x (axisymmetric: from +r) '
               'towards +y: 0 a tape lying flat, 90 one standing upright (a pancake coil). May be an expression of x, '
               'y; domains of different direction can also take one superconductor feature each.',
          tip='Direction of the wide side of the tape: 0 lies flat, 90 stands upright.'),)
_FACE_3D = tuple(
    Param(f'tape_normal_{axis}', 'float', default, label=f'Tape normal {axis}', unit='1', field_dependent=True,
          visible_if=_FACE,
          help='Normal of the wide face of the tape (a vector of any length, tape_normal_x / _y / _z; may be '
               'expressions of x, y, z).', tip='Direction at right angles to the wide side of the tape.')
    for axis, default in (('x', 0.0), ('y', 0.0), ('z', 1.0)))


def _face_params(grids) -> tuple:
    from ...core.constants import TRIANGLE_MESH
    return _FACE_2D if TRIANGLE_MESH in grids else _FACE_3D


def _expressions(values) -> dict:
    """Param name -> Expression of the law values that are no number."""
    return {name: values[name] for name in (*_LAW_VALUES, 'temperature') if isinstance(values.get(name), Expression)
            and not (name == 'critical_current_density' and values['field_dependence'] == TABLE)
            and not (name == 'temperature' and values['field_dependence'] != TABLE)}


def _own_problem(expressions, state_names, physics_name) -> str | None:
    """Text about a name of this physics' own state fields other than B, or None."""
    for name, expression in expressions.items():
        for state in sorted(expression.names):
            physics, field_name = state_names.get(state, (None, None))
            if physics == physics_name and field_name not in OWN_FIELDS:
                return (f"{name} reads {state}: of its own physics it may read {', '.join(OWN_FIELDS)} only (J and E "
                        'are what the law gives)')
    return None


def _normals(ctx, values, constants, count) -> np.ndarray:
    """Unit normals of the tape face: (d,), or (count, d) where the direction is an expression of the coordinates."""
    def number(value):
        if not isinstance(value, Expression):
            return float(value)
        return np.broadcast_to(np.asarray(value.evaluate({name: constants[name] for name in value.names}),
                                          dtype=np.float64), (count,))

    if 'tape_angle' in values:
        angle = np.radians(number(values['tape_angle']))
        return np.stack([-np.sin(angle), np.cos(angle)], axis=-1)
    normal = np.stack(np.broadcast_arrays(*(number(values[f'tape_normal_{axis}']) for axis in 'xyz')), axis=-1)
    length = np.sqrt(np.sum(normal * normal, axis=-1, keepdims=True))
    if not np.all(length > 0.0):
        raise ValueError('tape_normal_x, _y and _z are all 0: give the direction at right angles to the tape face')
    return normal / length


def law_arguments(ctx, solver, feature_spec, values, elements) -> dict:
    """critical_current, power_index, critical_field, kim_field and the further SuperconductorRegion fields of the
    feature's values over its mesh elements (sorted window elements)."""
    label = f"superconductor '{feature_spec.name}'"
    expressions = _expressions(values)
    state_names = ctx._state_names
    problem = _own_problem(expressions, state_names, solver.name)
    if problem is not None:
        raise ValueError(f'{label}: {problem}')
    dependence = values['field_dependence']
    used = frozenset().union(*(expression.names for expression in expressions.values()))
    face = [value for name, value in values.items() if name.startswith('tape_') and isinstance(value, Expression)]
    constants = {name: ctx.parameters[name] for name in used.union(*(value.names for value in face))
                 if name in ctx.parameters}
    if any(not value.names.isdisjoint(FIELD_COORDINATE_NAMES) for value in (*expressions.values(), *face)):
        size = ctx.domain.mesh.n_elements
        constants.update({axis: np.broadcast_to(np.asarray(to_host(grid), dtype=np.float64), (size,))[elements]
                          for axis, grid in ctx.masks.dynamic_coordinates().items()})
    states = {name: state_names[name] for name in sorted(used) if name in state_names and name not in constants}
    own = {name: field_name for name, (physics, field_name) in states.items() if physics == solver.name}
    references = tuple(name for name in states if name not in own)
    law = {name: ElementValue(f'{label}: {name}', expressions[name]) if name in expressions else values[name]
           for name in (*_LAW_VALUES, 'temperature')}
    critical, elliptic, kim = law['critical_current_density'], None, values['kim_field']
    if dependence == TABLE:
        check = model_check_of(ctx.domain)
        critical = CriticalCurrentTable(
            f'{label}: critical_current_table', values['critical_current_table'] or (),
            _normals(ctx, values, constants, elements.size), law['temperature'], planar='tape_angle' in values,
            beyond=lambda text: check.warn(text, 'extend the table to the values the run reaches',
                                           key=text.partition(' reaches ')[0]))
        kim = 0.0
    elif dependence == ELLIPTIC_KIM:
        elliptic = EllipticKim(_normals(ctx, values, constants, elements.size), kim, values['kim_field_along'],
                               values['kim_exponent'])
    return {'critical_current': critical, 'power_index': law['power_index'], 'critical_field': values['critical_field'],
            'kim_field': kim, 'normal_resistivity': law['normal_resistivity'], 'elliptic': elliptic,
            'names': ElementNames(elements, constants, own, references),
            'reads': frozenset(states[name][0] for name in references)}


def follow_states(ctx, solver, region) -> None:
    """Hands the other physics' state fields of the region's law to it, before the first step and whenever they
    changed (coupling.material_update.FieldLawInputs)."""
    names = region.names
    if not names.references:
        return
    from ...coupling.material_update import FieldLawInputs
    references = [(name, *ctx._state_names[name]) for name in names.references]
    read_state = ctx._state_reader(references)
    size = region.mask.size

    def read(physics_by_name):
        states = read_state(physics_by_name)
        return np.stack([np.broadcast_to(np.asarray(to_host(states[name]), dtype=np.float64), (size,))[names.elements]
                         for name in names.references])

    strides = {physics_spec.name: int(physics_spec.every) for physics_spec in ctx.spec.physics}
    ctx.time_updates.append(FieldLawInputs(
        f"superconductor '{region.name}'", solver.name, names, read,
        every=max(strides[physics] for _, physics, _ in references),
        source_fields=frozenset((physics, field_name) for _, physics, field_name in references)))


def _apply_superconductor(ctx, solver, feature_spec, values, selection):
    mask = np.asarray(to_host(ctx.domain_mask(selection.entities)), dtype=bool).reshape(-1)
    region = solver.add_superconductor(
        feature_spec.name, mask,
        **law_arguments(ctx, solver, feature_spec, values, np.flatnonzero(mask & solver.window)))
    region.joined = values.get('piece_connection') == JOINED
    follow_states(ctx, solver, region)
    return region


def _validate_superconductor(vctx, physics_spec, feature_spec, values):
    """Errors of the table, of own state fields the law cannot read and of a tape normal 0; warnings for a power_index
    below 5 (barely superconducting: nearly ohmic) and an elliptic law without a field."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    index = values.get('power_index')
    if isinstance(index, (int, float)) and index < 5.0:
        issues.append(Issue('warning', path, f'power_index {index:g} < 5: the power law is nearly ohmic (no '
                                             'critical-state behaviour)'))
    problem = _own_problem(_expressions(values), vctx.state_names, physics_spec.name)
    if problem is not None:
        issues.append(Issue('error', path, problem))
    dependence = values['field_dependence']
    if (dependence == ELLIPTIC_KIM and not (values['kim_field'] or values['kim_field_along'])
            and stays_idle(vctx, feature_spec.params, ('kim_field', 'kim_field_along'))):
        issues.append(Issue('warning', path, 'elliptic_kim with kim_field and kim_field_along 0: the critical current '
                                             'does not depend on the field; set the field of at least one of them'))
    if dependence == TABLE:
        rows = values['critical_current_table']
        rows = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 4))
        problem = table_problem(rows, 'tape_angle' in values)
        if problem is None and values['temperature'] is None and np.unique(rows[:, 2]).size > 1:
            problem = 'it has several temperatures: set temperature (a number or e.g. heat_T)'
        if problem is not None:
            issues.append(Issue('error', path, f'critical_current_table: {problem}'))
    elif dependence != KIM:
        normal = [values.get(f'tape_normal_{axis}', 1.0) for axis in 'xyz']
        if all(isinstance(value, (int, float)) and value == 0.0 for value in normal):
            issues.append(Issue('error', path, 'tape_normal_x, _y and _z are all 0: give the direction at right angles '
                                               'to the tape face'))
    return issues


class TemperatureWatch:
    """Warns once per superconductor whose law does not follow the temperature of the heat physics it heats (a loss
    coupling calls it at every transfer) when that rises by more than TEMPERATURE_RISE_WARNING in it."""

    def __init__(self, ctx, source, target):
        self.source, self.target, self.start = source, target, {}
        solver = ctx.sim.runner.physics[source]
        self.regions = [region for region in getattr(solver, 'superconductors', ()) if target not in region.reads]
        if self.regions:
            self.physics, self.check = ctx.sim.runner.physics, model_check_of(ctx.domain)
            self.read = ctx.for_physics(source)._state_reader([('T', target, 'T')])
            self.start = self._highest()

    def _highest(self) -> dict:
        temperature = np.asarray(to_host(self.read(self.physics)['T']), dtype=np.float64).reshape(-1)
        return {region.name: float(temperature[region.mask].max()) for region in self.regions}

    def __call__(self) -> None:
        if not self.regions:
            return
        highest = self._highest()
        for region in list(self.regions):
            if highest[region.name] - self.start[region.name] > TEMPERATURE_RISE_WARNING:
                self.regions.remove(region)
                self.check.warn(
                    f"physics '{self.source}': superconductor '{region.name}' has warmed from "
                    f"{self.start[region.name]:.4g} K to {highest[region.name]:.4g} K in '{self.target}', but its law "
                    'does not change with the temperature',
                    'it stays as superconducting as it was cold, above its critical temperature too. Write '
                    f'critical_current_density as an expression of {self.target}_T (and set normal_resistivity for a '
                    'quench)')


def superconductor_feature(grids, description=None) -> FeatureType:
    """The 'superconductor' FeatureType (solver.add_superconductor(name, mask, **law_arguments)); description None: the
    A-formulation text (magnetic_fields_transient)."""
    return FeatureType(SUPERCONDUCTOR_FEATURE, 'Superconductor (E-J power law)', 'domain_condition', 'domain',
                       params=_PARAMS + _face_params(grids) + (_PIECES if description is None else ()),
                       summary='Makes the selected domains superconducting with the E-J power law and reports their AC '
                               'loss per cycle. The critical current may depend on the field, its angle to a tape and '
                               'the temperature.',
                       description=(_SUPERCONDUCTOR_DESCRIPTION if description is None else description)
                       + LAW_DESCRIPTION,
                       apply=_apply_superconductor,
                       validate=_validate_superconductor, grids=tuple(grids))


def superconductor_scalar_names(physics_spec) -> list:
    """<feature>_loss / _energy / _cycle_loss per enabled superconductor feature."""
    return [f'{feature.name}_{key}' for feature in physics_spec.features
            if feature.enabled and feature.type == SUPERCONDUCTOR_FEATURE for key in SUPERCONDUCTOR_SCALAR_KEYS]


SUPERCONDUCTOR_SCALARS_HELP = (
    'per enabled superconductor <feature>_loss [W] (int J . E dV of the latest step), <feature>_energy [J] '
    '(cumulative) and <feature>_cycle_loss [J] (the loss over the last whole drive period, 0 before one)')
