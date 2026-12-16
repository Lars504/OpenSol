"""Field vocabulary of coefficient_form_pde: the dependent variables u, v, w (nodal), their gradients and time
derivatives (per element) and the coupled source slots; pde_field_infos picks those of an instance."""
from ...core.renderer import FieldInfo
from .coefficients import AXES, COUPLED_SLOTS, VARIABLE_NAMES, gradient_names

RENDERER_NAME = 'coefficient_form_pde'


def _variable_infos(variable, dimension) -> dict:
    infos = {variable: FieldInfo(variable, f'Dependent variable {variable}', signed=True, cmap='RdBu_r',
                                 primary=variable == VARIABLE_NAMES[0])}
    for axis, name in zip(AXES, gradient_names(variable, dimension)):
        infos[name] = FieldInfo(name, f'd{variable}/d{axis} (unit of {variable} per m)', signed=True,
                                cmap='RdBu_r')
    infos[f'{variable}t'] = FieldInfo(f'{variable}t', f'd{variable}/dt (unit of {variable} per s)', signed=True,
                                      cmap='RdBu_r')
    return infos


def pde_field_infos(n_variables, dimension) -> dict:
    """FieldInfo per field of an instance (n_variables variables, 2D or 3D), primary u first."""
    infos = {}
    for variable in VARIABLE_NAMES[:n_variables]:
        infos.update(_variable_infos(variable, dimension))
    for slot in COUPLED_SLOTS:
        infos[slot] = FieldInfo(slot, f'Coupled source {slot[-1]}', signed=True, cmap='RdBu_r')
    return infos


# every field any instance can have (PhysicsType.output_fields / state_fields: the 3D vocabulary, z gradients 3D only)
ALL_FIELD_INFOS = pde_field_infos(len(VARIABLE_NAMES), 3)
