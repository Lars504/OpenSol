"""Field vocabulary of moving_mesh: the mesh displacement (nodal P1), its magnitude and the deformed / reference
measure ratio per element (area_ratio on triangles, volume_ratio on tetrahedra: the mesh quality check, <= 0 is an
inverted element)."""
from ...core.renderer import FieldInfo

RENDERER_NAME = 'moving_mesh'
NODAL_FIELDS = ('mesh_displacement_x', 'mesh_displacement_y', 'mesh_displacement')
NODAL_FIELDS_3D = ('mesh_displacement_x', 'mesh_displacement_y', 'mesh_displacement_z', 'mesh_displacement')
ELEMENT_FIELDS = ('area_ratio',)
ELEMENT_FIELDS_3D = ('volume_ratio',)
COMPONENT_NAMES = ('x', 'y', 'z')
COUPLED_NAMES = ('coupled_x', 'coupled_y')   # the coupled (solid) displacement in prescribed expressions
COUPLED_NAMES_3D = ('coupled_x', 'coupled_y', 'coupled_z')

FIELD_INFOS = {
    'mesh_displacement_x': FieldInfo('mesh_displacement_x', 'Mesh displacement x', unit='m', signed=True,
                                     cmap='RdBu_r'),
    'mesh_displacement_y': FieldInfo('mesh_displacement_y', 'Mesh displacement y', unit='m', signed=True,
                                     cmap='RdBu_r'),
    'mesh_displacement': FieldInfo('mesh_displacement', 'Mesh displacement magnitude', unit='m', primary=True),
    'area_ratio': FieldInfo('area_ratio', 'Deformed / reference element area', unit='1'),
}
THREE_D_FIELD_INFOS = {   # tetrahedra: these replace area_ratio
    'mesh_displacement_z': FieldInfo('mesh_displacement_z', 'Mesh displacement z', unit='m', signed=True,
                                     cmap='RdBu_r'),
    'volume_ratio': FieldInfo('volume_ratio', 'Deformed / reference element volume', unit='1'),
}


def field_infos(dimension) -> dict:
    """FieldInfos of the fields a moving mesh of `dimension` (2 triangles, 3 tetrahedra) publishes."""
    if dimension == 2:
        return dict(FIELD_INFOS)
    infos = {name: info for name, info in FIELD_INFOS.items() if name != 'area_ratio'}
    infos.update(THREE_D_FIELD_INFOS)
    return infos


def vocabulary(dimension) -> tuple:
    """(nodal fields, element fields, coupled names) of a moving mesh of `dimension`."""
    if dimension == 2:
        return NODAL_FIELDS, ELEMENT_FIELDS, COUPLED_NAMES
    return NODAL_FIELDS_3D, ELEMENT_FIELDS_3D, COUPLED_NAMES_3D
