"""Which material values are field laws a physics solves itself: field_law(spec, registry, material, property) finds a
coefficient written as an expression of the magnitude of the physics' own field (sigma_dc of |E| in electric_currents
and electric_currents_ac, eps_dc of |E| in electrostatics, both in electric_currents_transient) and says whether the
solver takes it over or, with the reason, it stays a state-dependent value of the coupling loop (time steps: the value
of the step before). The one CPU rule for the builder, validation and the estimates."""
import ast
from dataclasses import dataclass

from .definition_helpers import dynamic_material_values, material_follows_state, spec_merged_materials
from .definition_infinite import has_infinite_elements
from .expressions import (Expression, ExpressionError, compile_expression, expression_from_tree, parse_expression,
                          referenced_names)
from .schema import FREE_MESH_KINDS, known_physics, state_field_names

FIELD_MAGNITUDE = 'E_abs'         # state field |E| of the potential types, and the law expression's name of it
_PLANE_COMPONENTS = ('E_x', 'E_y')
TRANSIENT_TYPE, HARMONIC_TYPE = 'electric_currents_transient', 'electric_currents_ac'
STATIC_TYPE = 'electric_currents'
# physics type -> its isotropic properties that can be field laws (HARMONIC_TYPE eps_dc: always with a reason)
LAW_PROPERTIES = {STATIC_TYPE: ('sigma_dc',), 'electrostatics': ('eps_dc',),
                  TRANSIENT_TYPE: ('sigma_dc', 'eps_dc'), HARMONIC_TYPE: ('sigma_dc', 'eps_dc')}
_PROPERTY_NAMES = tuple(dict.fromkeys(name for names in LAW_PROPERTIES.values() for name in names))
# time-dependent types: values that turn the law's coefficient (or a part of it) into a relaxation term
_RELAXATION_PROPERTIES = {'sigma_dc': ('drude_tau',),
                          'eps_dc': ('relaxation_delta_eps', 'debye_poles', 'lorentz_poles', 'eps_dc_loss')}
_COMPONENT_SUFFIXES = ('_xx', '_yy', '_zz', '_xy')


@dataclass(frozen=True)
class FieldLawSpec:
    """A material value that depends on |E| of `physics`: `expression` reads it as FIELD_MAGNITUDE; `state_names` are
    the other state fields it reads; reason: why the coupling loop keeps it ('' = the physics solves it)."""
    physics: str
    property_name: str
    expression: Expression
    state_names: frozenset
    reason: str = ''

    @property
    def solved(self) -> bool:
        return not self.reason


def field_law(spec, registry, material, property_name):
    """FieldLawSpec of a material's property value, None when it is no expression of |E| of a physics that solves such
    laws (malformed expressions too: validation reports them). In a 2D model E_x**2 + E_y**2 and hypot(E_x, E_y) of the
    physics count as |E|; in 3D only E_abs does (E_z is not readable in expressions)."""
    if not isinstance(material.properties, dict):
        return None
    value = material.properties.get(property_name)
    if not isinstance(value, str) or property_name not in _PROPERTY_NAMES:
        return None
    fields = state_field_names(spec, registry)
    try:
        read = {name: fields[name] for name in referenced_names(value) if name in fields}
        for physics_spec, _ in known_physics(spec, registry):
            if property_name not in LAW_PROPERTIES.get(physics_spec.type, ()):
                continue
            own = {name: field for name, (physics, field) in read.items() if physics == physics_spec.name}
            if not {FIELD_MAGNITUDE, *_PLANE_COMPONENTS}.isdisjoint(own.values()):
                return _law_of(spec, registry, material, property_name, physics_spec, own, frozenset(read))
    except ExpressionError:
        return None
    return None


def field_laws(spec, registry, physics_name=None):
    """Yield (material, FieldLawSpec) of every field law of the spec (of one physics)."""
    for material in spec.materials:
        for property_name in _PROPERTY_NAMES:
            law = field_law(spec, registry, material, property_name)
            if law is not None and physics_name in (None, law.physics):
                yield material, law


def rebuilt_by_state(context, property_names) -> bool:
    """material_follows_state (estimates) without the field laws the physics solves itself: whether a state or the time
    re-writes one of property_names of its operator from outside."""
    solved = {(material.name, law.property_name) for material, law in field_laws(
        context.spec, context.registry, context.physics_spec.name) if law.solved}
    return (any((material.name, name) not in solved
                for material, name in dynamic_material_values(context.spec, context.registry, property_names))
            or material_follows_state(context, ()))   # couplings that rewrite the material arrays


def _law_of(spec, registry, material, property_name, physics_spec, own, read) -> FieldLawSpec:
    """The FieldLawSpec of a value that reads fields `own` ({name: field}) of physics_spec and the names `read`."""
    if FIELD_MAGNITUDE not in own and FIELD_MAGNITUDE in referenced_names(material.properties[property_name]):
        reason = f'{FIELD_MAGNITUDE} is also the name of something else there'
        return FieldLawSpec(physics_spec.name, property_name, compile_expression(material.properties[property_name]),
                            read - set(own), reason)
    names = {field: {name for name, own_field in own.items() if own_field == field}
             for field in (FIELD_MAGNITUDE, *_PLANE_COMPONENTS)}
    tree = _MagnitudeNames(names, plane=not spec.is_3d).visit(parse_expression(material.properties[property_name]))
    expression = expression_from_tree(tree)
    left = sorted(expression.names & set(own) - {FIELD_MAGNITUDE})
    reason = (f'it also reads {", ".join(left)} of the same physics' if left else
              _loop_reason(spec, registry, material, property_name, physics_spec))
    return FieldLawSpec(physics_spec.name, property_name, expression, read - set(own), reason)


def _loop_reason(spec, registry, material, property_name, physics_spec) -> str:
    """Why the physics cannot solve an |E| law of property_name itself ('' = it can)."""
    from ..physics.potential.definition_space_charge import reads_permittivity
    from ..physics.potential.hall import AMR_FEATURE, HALL_FEATURE
    from ..physics.potential.mhd import EMF_COUPLING
    from ..physics.potential.piezoresistive import PIEZORESISTIVE_COUPLING
    from ..physics.potential.solver import SEEBECK_COUPLING
    if physics_spec.type == HARMONIC_TYPE and property_name != 'sigma_dc':
        return 'it solves for one sinusoid with a linear permittivity (electric_currents_transient solves it)'
    mesh = spec.find_mesh(physics_spec)
    if mesh is None or mesh.kind not in FREE_MESH_KINDS:
        return 'rectangular cells have no Newton solve for it (triangles and tetrahedra do)'
    components = [property_name + suffix for suffix in _COMPONENT_SUFFIXES
                  if material.properties.get(property_name + suffix) is not None]
    if components:
        return f'the material also sets {", ".join(components)} (an anisotropic law)'
    readers = [other.name for other, physics_type in known_physics(spec, registry)
               if other.name != physics_spec.name
               and any(param.name == property_name for param in physics_type.material_properties)
               and (property_name != 'eps_dc' or reads_permittivity(other, STATIC_TYPE))]
    if readers:
        return f'{", ".join(readers)} reads {property_name} too'
    if has_infinite_elements(physics_spec):
        return 'infinite elements stretch the operator, not the law'
    drives = [coupling.name for coupling in spec.couplings if coupling.enabled and coupling.target == physics_spec.name
              and coupling.type in (SEEBECK_COUPLING, EMF_COUPLING, PIEZORESISTIVE_COUPLING)]
    if drives:
        return f'coupling {", ".join(drives)} adds a drive or a tensor that multiplies the conductivity'
    galvanomagnetic = [feature.name for feature in physics_spec.features
                       if feature.enabled and feature.type in (HALL_FEATURE, AMR_FEATURE)]
    if galvanomagnetic:
        return f'{", ".join(galvanomagnetic)} makes the conductivity a tensor'
    timed = physics_spec.type in (TRANSIENT_TYPE, HARMONIC_TYPE)
    return _relaxation_reason(spec, material, property_name) if timed else ''


def _relaxation_reason(spec, material, property_name) -> str:
    """_loop_reason of what only the time-dependent types have: relaxation terms of the law's own coefficient and
    ferroelectric hysteresis anywhere (library values count)."""
    def present(value):
        return value is not None and value != 0 and value != []
    for entry, properties, _ in spec_merged_materials(spec):
        if properties is None:
            continue
        if entry is material:
            relaxing = [name for name in _RELAXATION_PROPERTIES[property_name] if present(properties.get(name))]
            if relaxing:
                return f'the material also sets {", ".join(relaxing)} (a relaxation of the same quantity)'
        if entry.selection and present(properties.get('ferro_ps')):
            return f"material '{entry.name}' is ferroelectric, which has a Newton iteration of its own"
    return ''


class _MagnitudeNames(ast.NodeTransformer):
    """Rewrites every spelling of the own |E| as the name FIELD_MAGNITUDE: its state names, hypot(E_x, E_y) and the sum
    E_x**2 + E_y**2 (as FIELD_MAGNITUDE**2); the plane forms only with plane True."""

    def __init__(self, names, plane):
        self._magnitude = names[FIELD_MAGNITUDE]
        self._axes = [names[component] for component in _PLANE_COMPONENTS]
        self._plane = plane

    def visit_Name(self, node):
        return ast.Name(FIELD_MAGNITUDE, ast.Load()) if node.id in self._magnitude else node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if self._plane and isinstance(node.op, ast.Add):
            if {self._squared_axis(node.left), self._squared_axis(node.right)} == {0, 1}:
                return ast.BinOp(ast.Name(FIELD_MAGNITUDE, ast.Load()), ast.Pow(), ast.Constant(2.0))
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if self._plane and node.func.id == 'hypot' and {self._axis(argument) for argument in node.args} == {0, 1}:
            return ast.Name(FIELD_MAGNITUDE, ast.Load())
        return node

    def _axis(self, node):
        """0 / 1 for a name of the own E_x / E_y, else None."""
        if isinstance(node, ast.Name):
            for axis, names in enumerate(self._axes):
                if node.id in names:
                    return axis
        return None

    def _squared_axis(self, node):
        """_axis of the squared operand (E_x**2, E_x*E_x, pow(E_x, 2)), else None."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            axis = self._axis(node.left)
            return axis if axis is not None and axis == self._axis(node.right) else None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            base, exponent = node.left, node.right
        elif isinstance(node, ast.Call) and node.func.id == 'pow':
            base, exponent = node.args
        else:
            return None
        return self._axis(base) if isinstance(exponent, ast.Constant) and exponent.value == 2.0 else None
