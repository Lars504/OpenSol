"""Field vocabulary of moving_mesh: the mesh displacement (nodal P1), its magnitude and the deformed / reference area
ratio per element (the mesh quality check: <= 0 is an inverted element)."""
from ...core.renderer import FieldInfo

RENDERER_NAME = 'moving_mesh'
NODAL_FIELDS = ('mesh_displacement_x', 'mesh_displacement_y', 'mesh_displacement')
ELEMENT_FIELDS = ('area_ratio',)
COMPONENT_NAMES = ('x', 'y')
COUPLED_NAMES = ('coupled_x', 'coupled_y')   # the coupled (solid) displacement in prescribed expressions

FIELD_INFOS = {
    'mesh_displacement_x': FieldInfo('mesh_displacement_x', 'Mesh displacement x', unit='m', signed=True,
                                     cmap='RdBu_r'),
    'mesh_displacement_y': FieldInfo('mesh_displacement_y', 'Mesh displacement y', unit='m', signed=True,
                                     cmap='RdBu_r'),
    'mesh_displacement': FieldInfo('mesh_displacement', 'Mesh displacement magnitude', unit='m', primary=True),
    'area_ratio': FieldInfo('area_ratio', 'Deformed / reference element area', unit='1'),
}
