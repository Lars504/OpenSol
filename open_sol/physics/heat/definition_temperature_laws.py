"""Model layer of the heat features that follow the temperature in the Newton loop (nonlinear): convection with h(T) or
natural convection in air, and the heat of a current along the bar (parameters, apply, scalar outputs, validation).
Used by definition.py; imports no definition module of a physics."""
import math

import numpy as np

from ...core.backend import array_module_of, to_host
from ...core.box_values import BoxValues
from ...core.constants import FREE_MESH_KINDS
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces, touch_factor
from ...fem.mesher import MERGE_TOLERANCE
from ...fem.object_surfaces import object_facets
from ...model.definition_helpers import is_axisymmetric, merged_materials, perimeter_flux_weights, plain_number
from ...model.expressions import (FIELD_COORDINATE_NAMES, TIME_NAMES, ExpressionError, compile_expression,
                                  evaluate_scalar, is_identifier)
from ...model.schema import THERMAL_NOISE_STUDY, Issue, Param, feature_path
from .air_convection import (ATMOSPHERE, CYLINDER, PLATE_DOWN, PLATE_UP, SHAPES, VERTICAL_PLATE, AirLaw, ConvectionLaw)
from .current_heating import REFERENCE_TEMPERATURE, ResistivityLaw, SectionConductivity

CONVECTION_FEATURE = 'convection'
CURRENT_FEATURE = 'current_heating'
FIXED, EXPRESSION = 'value', 'expression'   # convection.h_from, beside the SHAPES of air_convection
CONVECTION_SCALARS = ('h_mean', 'h_min', 'h_max')   # <feature>_<suffix> of a convection whose h follows T
CURRENT_SCALARS = ('heat_per_length', 'voltage_per_length', 'resistance_per_length')
CONDUCTIVITY_NAMES = ('sigma_dc_zz', 'sigma_dc')   # the first one a material sets: the current runs along z
COEFFICIENT_NAME, REFERENCE_NAME = 'resistivity_temperature_coefficient', 'resistivity_reference_temperature'
CURRENT_MATERIAL_NAMES = CONDUCTIVITY_NAMES + (COEFFICIENT_NAME, REFERENCE_NAME)

MATERIAL_PROPERTIES = (
    Param(COEFFICIENT_NAME, 'float', None, label='Temperature coefficient of resistivity', unit='1/K', optional=True,
          help='alpha in the resistivity 1 / sigma_dc x (1 + alpha (T - T_ref)) of the current_heating feature, the '
               'only reader (T_ref: resistivity_reference_temperature). Copper 0.00393, conductor aluminium 0.00403. '
               'An electric or magnetic physics takes the law as sigma_dc written as an expression of heat_T; '
               'current_heating reads such an expression too and then leaves alpha out.',
          tip='How much the electrical resistance rises per kelvin, as a fraction of its value at the reference '
              'temperature.\n\nTypical: copper 0.0039, aluminium 0.0040, resistance alloys near 0. Used by the heat '
              'source of a current along a bar.'),
    Param(REFERENCE_NAME, 'float', None, label='Reference temperature of the resistivity', unit='K', min=0.0,
          min_exclusive=True, optional=True,
          help=f'T_ref at which sigma_dc and resistivity_temperature_coefficient hold; unset: {REFERENCE_TEMPERATURE} '
               '(20 C, the usual statement of data sheets and of the library).',
          tip='Temperature at which the conductivity and its temperature coefficient are stated.\n\n'
              'Left empty: 293.15 K (20 C), as most data sheets do.'),
)

_AIR = (('h_from', SHAPES),)
CONVECTION_LAW_PARAMS = (
    Param('h_from', 'choice', FIXED, label='Coefficient from', choices=(FIXED, EXPRESSION) + SHAPES,
          choice_labels=((FIXED, 'A number'), (EXPRESSION, 'An expression of the surface temperature'),
                         (VERTICAL_PLATE, 'Still air: vertical plate or edge'),
                         (PLATE_UP, 'Still air: horizontal plate, facing up'),
                         (PLATE_DOWN, 'Still air: horizontal plate, facing down'),
                         (CYLINDER, 'Still air: horizontal cylinder')),
          help='value: the number h. expression: h_expression. air_...: natural (free) convection in still air, h from '
               'the surface temperature, T_ext and length at every point of the surface: air_vertical_plate '
               'Churchill-Chu 1975 (laminar form to Ra = 1e9, Ra <= 1e12); air_horizontal_cylinder Churchill-Chu 1975 '
               '(Ra <= 1e12); air_horizontal_plate_up / _down McAdams as in Incropera (warm side up 1e4 <= Ra <= '
               '1e11, warm side down 1e5 <= Ra <= 1e10; a surface colder than the air swaps them). Air at the mean of '
               'surface and air temperature (200 - 800 K), U.S. Standard Atmosphere 1976. Outside these ranges a run '
               'warning. The section does not know where up is: name the shape per surface, one feature each.',
          tip='How the heat transfer coefficient is found.\n\n'
              '- A number: you type it.\n'
              '- An expression: it follows the temperature of the surface by your own formula.\n'
              '- Still air: from published formulas for warm surfaces in resting air. Choose the shape and the '
              'position of the surface yourself; use one feature for each kind of surface.'),
    Param('h_expression', 'expression', None, label='Coefficient as an expression', unit='W/(m^2 K)', optional=True,
          variables=('T', 'T_ext'), visible_if=(('h_from', (EXPRESSION,)),),
          help='h from the surface temperature T and T_ext [K] (and parameters), e.g. "1.32*(abs(T - T_ext)/L)**0.25". '
               'Smooth, finite and >= 0 at every temperature met.',
          tip='The coefficient as a formula of the surface temperature T and the ambient temperature T_ext, both in '
              'kelvin.\n\nExample: 2.5*abs(T - T_ext)**0.25'),
    Param('length', 'float', None, label='Characteristic length', unit='m', min=0.0, min_exclusive=True, optional=True,
          visible_if=_AIR,
          help='Of the still-air formulas, required by them: height of a vertical plate (a bar on edge: its height), '
               'area / perimeter of a horizontal plate (half the width of a long strip), diameter of a cylinder. The '
               'height and not the drawn part of it in a half model.',
          tip='The size that the formula asks for.\n\n'
              '- Vertical plate or edge: its height.\n'
              '- Horizontal plate: area divided by perimeter; for a long strip half its width.\n'
              '- Horizontal cylinder: its diameter.'),
    Param('pressure', 'float', ATMOSPHERE, label='Air pressure', unit='Pa', min=0.0, min_exclusive=True,
          visible_if=_AIR, help='Of the still-air formulas (h grows about as its square root); about 80000 at 2000 m.',
          tip='Pressure of the surrounding air. Lower at altitude, where air cools less.\n\nSea level: 101325 Pa.'),
)

CURRENT_PARAMS = (
    Param('current', 'float', 1.0, label='Current', unit='A', time_dependent=True, follows_parameters=True,
          help='Total current along z through all selected cells together, of the whole bar (a half or quarter model '
               'carries its part): a direct current or the rms value of an alternating one. Of t: taken at the start '
               'of every step; an oscillating current enters as its rms value, not as sin(...). Follows reuse_build.',
          tip='Total current through the selected section, also when only half of a symmetric bar is drawn.\n\n'
              'Direct current, or the rms value of an alternating current. It may change in time: write it as an '
              'expression of t.'),
)


# ---- convection ----
def convection_follows(params) -> bool:
    """Whether raw convection params find h from the temperature."""
    return isinstance(params, dict) and params.get('h_from', FIXED) != FIXED


def _expression_coefficient(expression, parameters, ambient):
    """h(T) of arrays (any backend) from h_expression; a parameter named T or T_ext is hidden by the variable."""
    namespace = {**parameters, 'T_ext': float(ambient)}

    def coefficient(temperature):
        namespace['T'] = temperature
        return expression.evaluate(namespace, xp=array_module_of(temperature))
    return coefficient


def convection_law(values, parameters, label):
    """The ConvectionLaw of resolved convection values, None for a fixed h; ValueError for a missing entry."""
    source, ambient = values['h_from'], values['T_ext']
    if source == FIXED:
        return None
    if source == EXPRESSION:
        if values['h_expression'] is None:
            raise ValueError(f"{label}: h_from 'expression' needs h_expression")
        return ConvectionLaw(_expression_coefficient(values['h_expression'], parameters, ambient), ambient, label)
    if values['length'] is None:
        raise ValueError(f"{label}: h_from '{source}' needs a length")
    return AirLaw(source, values['length'], ambient, label, values['pressure'])


def perimeter_cells(perimeter, feature_spec, objects):
    """The perimeter cells of the objects on a tensor mesh (a mask, or weights > 0) as given; ValueError without any."""
    cells = perimeter.values if isinstance(perimeter, BoxValues) else perimeter
    if not bool((cells > 0).any()):
        raise ValueError(f"{feature_spec.type} '{feature_spec.name}': {', '.join(objects)} has no perimeter to act on "
                         'inside the window (on rectangular cells the window edge is no perimeter): select the outer '
                         'faces instead')
    return perimeter


class ConvectionCoefficient:
    """Runtime object of a convection whose h follows T: reports h over its surface."""

    def __init__(self, name, terms):
        self.name, self.terms = name, tuple(terms)

    def feature_scalars(self, solver) -> dict:
        """{<feature>_h_mean (by area), _h_min, _h_max}; {} before the first solve, for a feature name that is no
        identifier, or where later face conditions took its place."""
        terms = [term for term in self.terms if term in solver.state_terms]
        if not solver.n_solves or not terms or not is_identifier(self.name):
            return {}
        values, areas = (np.concatenate(parts) for parts in zip(*(term.coefficients() for term in terms)))
        return {f'{self.name}_h_mean': float(values @ areas / areas.sum()), f'{self.name}_h_min': float(values.min()),
                f'{self.name}_h_max': float(values.max())}


def apply_convection_law(ctx, solver, feature_spec, selection, law) -> ConvectionCoefficient:
    """The law on outer faces and object perimeters (tensor: the boundary cells with their staircase weights, also with
    conformal_boundaries; element meshes: the outline edges / faces)."""
    terms = [solver.add_face_convection(face, law) for face in selection.outer_faces]
    if selection.objects:
        if ctx.domain.grid_kind in FREE_MESH_KINDS:
            terms.append(solver.add_entity_convection(object_facets(ctx, solver, selection.objects), law))
        else:
            weights = perimeter_cells(perimeter_flux_weights(ctx, solver, selection.objects), feature_spec,
                                      selection.objects)
            terms.append(solver.add_perimeter_convection(weights, law))
    return ConvectionCoefficient(feature_spec.name, terms)


def validate_convection(vctx, physics_spec, feature_spec, values, start_temperature, azimuthal_order) -> list:
    """Errors of a convection whose h follows T: a missing expression or length, an azimuthal order m != 0, an
    expression that is not finite and >= 0 at T0 and a little above and below."""
    source, path = values['h_from'], feature_path(physics_spec, feature_spec)
    if source == FIXED:
        return []
    issues = []
    if azimuthal_order:
        issues.append(Issue('error', path, 'h depends on the temperature, which needs azimuthal_order 0: at an order '
                                           'm != 0 the solve gives the amplitude of cos(m phi), not a temperature'))
    if source != EXPRESSION:
        if values['length'] is None:
            issues.append(Issue('error', path, f"h_from '{source}' needs a length: the height of a vertical plate, "
                                               'area / perimeter of a horizontal one, the diameter of a cylinder'))
        return issues
    expression = values['h_expression']
    if expression is None:
        return issues + [Issue('error', path, "h_from 'expression' needs h_expression, the heat transfer coefficient "
                                              'as an expression of the surface temperature T and of T_ext')]
    if start_temperature is None:
        return issues
    temperatures = float(start_temperature) * np.array([1.0, 1.0 - 1e-3, 1.0 + 1e-3])
    try:
        at_start = np.broadcast_to(np.asarray(
            _expression_coefficient(expression, vctx.parameters, values['T_ext'])(temperatures)), temperatures.shape)
        valid = not np.iscomplexobj(at_start) and bool(np.all(np.isfinite(at_start) & (at_start >= 0.0)))
    except (ExpressionError, ArithmeticError, TypeError, ValueError) as exc:
        return issues + [Issue('error', path, f'h_expression does not evaluate at T0: {exc}')]
    if not valid:
        wrong = int(np.argmin(np.isfinite(at_start) & (np.real(at_start) >= 0.0)))
        issues.append(Issue('error', path, f'h_expression must be finite and >= 0, but at a surface temperature of '
                                           f'{temperatures[wrong]:.5g} K (near T0) it is {at_start[wrong]:.4g}: take '
                                           'abs(T - T_ext) under a root'))
    return issues


# ---- a current along the bar ----
class BarCurrent:
    """Runtime object of a current_heating feature: its totals per length of the bar."""

    def __init__(self, name, term):
        self.name, self.term = name, term

    def feature_scalars(self, solver) -> dict:
        if not solver.n_solves or not is_identifier(self.name):
            return {}
        return {f'{self.name}_{suffix}': value for suffix, value in zip(CURRENT_SCALARS, self.term.totals())}


def _conductivity_entry(properties):
    """(name, raw value) of the conductivity along z of merged material properties, (None, None) without one."""
    for name in CONDUCTIVITY_NAMES:
        if properties.get(name) is not None:
            return name, properties[name]
    return None, None


def _foreign_problem(raw, parameters, state_names, physics_name) -> str:
    """Why an expression of sigma_dc cannot be read ('' when it can): a name other than parameters, x, y and the
    temperature of this physics."""
    if not isinstance(raw, str):
        return ''
    own = {name for name, (physics, field) in state_names.items() if (physics, field) == (physics_name, 'T')}
    foreign = sorted(compile_expression(raw).names - set(parameters) - FIELD_COORDINATE_NAMES - own)
    if not foreign:
        return ''
    return (f'uses {", ".join(foreign)}: the heat of a current reads a conductivity of parameters, x, y and the '
            f"temperature of '{physics_name}' only" + (' (let the current depend on t instead)'
                                                       if TIME_NAMES.intersection(foreign) else ''))


def _region_conductivity(ctx, physics_name, region, pick):
    """sigma(T) of one material on the cells `pick` takes from a full-grid array, None without a conductivity."""
    name, raw = _conductivity_entry(region.properties)
    if name is None:
        return None
    state_names = ctx._state_names
    problem = _foreign_problem(raw, ctx.parameters, state_names, physics_name)
    if problem:
        raise ValueError(f"material '{region.name}' {name} {problem}")
    names = compile_expression(raw).names if isinstance(raw, str) else frozenset()
    if state_names.keys() & names - set(ctx.parameters):   # a law of T: nothing else scales it
        expression = compile_expression(raw)
        namespace = {**{axis: pick(grid) for axis, grid in ctx.masks.field_coordinates().items()}, **ctx.parameters}
        own = [state for state in state_names if state not in ctx.parameters]

        def conductivity(temperature):
            namespace.update(dict.fromkeys(own, temperature))
            return expression.evaluate(namespace, xp=array_module_of(temperature))
        return conductivity
    value = ctx.eval_field(raw, mask=region.mask)
    if isinstance(value, ctx.xp.ndarray):
        value = pick(value)
    elif value == 0.0:
        return None
    coefficient, reference = (None if region.properties.get(entry) is None
                              else evaluate_scalar(region.properties[entry], ctx.parameters)
                              for entry in (COEFFICIENT_NAME, REFERENCE_NAME))
    return ResistivityLaw(value, coefficient or 0.0, REFERENCE_TEMPERATURE if reference is None else reference)


def _reached_planes(ctx, solver, member, elements) -> set:
    """The model mirror planes the section touches."""
    planes, reached = mirror_faces(ctx.spec), set()
    if ctx.domain.grid_kind not in FREE_MESH_KINDS:
        for face in planes:
            row = member[0 if face.endswith('lo') else -1] if face[0] == 'x' else (
                member[:, 0 if face.endswith('lo') else -1])
            if bool(row.any()):
                reached.add(face)
        return reached
    mesh = ctx.domain.mesh
    points = mesh.points[np.unique(mesh.triangles[elements])]
    low, high = np.asarray(mesh.window[:2]), np.asarray(mesh.window[2:])
    tolerance = MERGE_TOLERANCE * float(np.max(high - low))
    for face in planes:
        axis = 'xy'.index(face[0])
        plane = (low if face.endswith('lo') else high)[axis]
        if (np.abs(points[:, axis] - plane) <= tolerance).any():
            reached.add(face)
    return reached


def apply_current_heating(ctx, solver, feature_spec, values, selection) -> BarCurrent:
    """The current through the conducting cells / elements of the selection; a value of t or of a live parameter of a
    reused sweep build changes the current alone."""
    label = f"heat '{solver.name}', {feature_spec.type} '{feature_spec.name}'"
    xp, elements = ctx.xp, None
    free = ctx.domain.grid_kind in FREE_MESH_KINDS
    window = slice(None) if free else solver.system.window
    member = ctx.domain_mask(selection.entities)[window]
    conducting = xp.zeros(member.shape, dtype=bool)
    regions = [region for region in ctx.material_regions if _conductivity_entry(region.properties)[0] is not None]
    for region in regions:
        conducting |= member & region.mask[window]
    cells = xp.flatnonzero(conducting)
    parts = []
    for region in regions:
        positions = xp.flatnonzero(region.mask[window].reshape(-1)[cells])
        if not int(positions.size):
            continue
        chosen = cells[positions]

        def pick(grid, chosen=chosen):
            values = xp.broadcast_to(grid, region.mask.shape)[window].reshape(-1)[chosen].astype(np.float64)
            return to_host(values) if free else values
        function = _region_conductivity(ctx, solver.name, region, pick)
        if function is not None:
            parts.append((positions, function))
    if not parts:
        raise ValueError(f'{label}: no selected cell has a conductivity: give the material of the bar its sigma_dc')
    if free:
        cells = elements = to_host(cells)
        parts = [(to_host(positions), function) for positions, function in parts]
    share = 1.0 / touch_factor(mirror_faces(ctx.spec), _reached_planes(ctx, solver, conducting, elements))
    term = solver.add_current_heating(cells, SectionConductivity(parts, label), 0.0, share, label)

    def set_current(value):
        term.current = float(value)
    ctx.follow_time(values['current'], set_current, solver, f"feature '{feature_spec.name}' current")
    ctx.follow_parameters(feature_spec.params, values, ('current',), set_current, solver,
                          f"feature '{feature_spec.name}'")
    return BarCurrent(feature_spec.name, term)


def validate_current_heating(vctx, physics_spec, feature_spec, values, settings_values) -> list:
    """Errors: no planar Cartesian section, a thermal_noise study, no material with a conductivity, a conductivity of
    time or of another field, a coefficient without effect (a warning)."""
    path, issues, spec = feature_path(physics_spec, feature_spec), [], vctx.spec
    if (spec.is_3d or spec.dimensions == 1 or spec.domain.coordinates != 'cartesian'
            or is_axisymmetric(settings_values)):
        issues.append(Issue('error', path, 'the current runs along z through the drawn section: this needs a planar '
                                           'Cartesian 2D model (elsewhere: electric currents with the coupling '
                                           'currents_heat_joule)'))
    if vctx.study_type == THERMAL_NOISE_STUDY:
        issues.append(Issue('error', path, 'the thermal_noise study has no steady current: disable the feature'))
    conducts = False
    for material, properties, _ in merged_materials(vctx):
        if properties is None:   # reported at the material
            conducts = True
            continue
        if not material.selection:
            continue
        name, raw = _conductivity_entry(properties)
        conducts = conducts or name is not None and plain_number(raw, vctx.parameters) != 0.0
        if name is None or not (set(material.selection) & set(feature_spec.selection or ())
                                or 'all' in material.selection):
            continue
        try:
            problem = _foreign_problem(raw, vctx.parameters, vctx.state_names, physics_spec.name)
        except ExpressionError:   # reported at the material
            continue
        if problem:
            issues.append(Issue('error', path, f"material '{material.name}': {name} {problem}"))
            continue
        states = vctx.state_names.keys() - set(vctx.parameters)
        follows = isinstance(raw, str) and compile_expression(raw).names & states
        if not follows and properties.get(COEFFICIENT_NAME) is None:
            issues.append(Issue('info', path, f"material '{material.name}' has no {COEFFICIENT_NAME}: its resistance "
                                              f'does not rise with the temperature (0 says that this is meant)'))
        elif follows and (material.properties or {}).get(COEFFICIENT_NAME) is not None:
            issues.append(Issue('warning', path, f"material '{material.name}': {name} already follows the temperature, "
                                                 f'so {COEFFICIENT_NAME} is not applied: remove one of the two'))
    if not conducts:
        issues.append(Issue('error', path, 'no material has an electrical conductivity: give the material of the bar '
                                           'its sigma_dc (library copper and aluminum_1350 have it)'))
    return issues


def current_heating_memory(values, n_selected_cells, mesh) -> MemoryEstimate:
    """Per cell of the section: indices, the positions per material, area, applied conductance and drive, heat (of the
    source, the point, the loop's start, the other cells), point, solved and conductivity arrays, slope and weight; the
    loads and the kept first solution of a round on the whole mesh [float64 booked]."""
    items = (('current along the bar (per cell)', 14 * n_selected_cells * FLOAT64_BYTES),)
    unknowns = (int(mesh.n_nodes + mesh.n_edges) if mesh.kind in FREE_MESH_KINDS else math.prod(mesh.window_axis_cells))
    loads = (('current along the bar: heat of the Newton rounds (4 vectors)', 4 * unknowns * FLOAT64_BYTES),)
    return MemoryEstimate.from_items(**(dict(host_items=items + loads) if mesh.kind in FREE_MESH_KINDS
                                        else dict(items=items, run_items=loads)))


# ---- shared ----
def scalar_suffixes(feature) -> tuple:
    """The scalar outputs a feature of this module declares."""
    if feature.type == CURRENT_FEATURE:
        return CURRENT_SCALARS
    return CONVECTION_SCALARS if feature.type == CONVECTION_FEATURE and convection_follows(feature.params) else ()


def temperature_law_features(physics_spec) -> list:
    """Enabled features of this module that make the heat problem follow its own temperature (a current counts: its
    resistivity usually does)."""
    return [feature for feature in physics_spec.features
            if feature.enabled and (feature.type == CURRENT_FEATURE or feature.type == CONVECTION_FEATURE
                                    and convection_follows(feature.params))]
