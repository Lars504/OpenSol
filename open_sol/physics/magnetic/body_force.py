"""Magnetic force on a body (the shared 'force_calculation' feature of model.definition_force): the (B, H) pair of
magnetoelastic.stress_fields (the solver's own constitutive H: saturation, magnets, AC peak phasors time-averaged)
for the Maxwell stress T = H B - 1/2 (H . B) I, and the FeatureTypes of magnetostatics (2D), magnetostatics_3d,
magnetic_fields_ac and magnetic_fields_ac_3d. The coils' Lorentz totals (<coil>_force_*) stay the solvers' own."""
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.definition_force import force_feature_type
from .magnetoelastic import stress_fields


def magnetic_force_fields(solver) -> tuple:
    """(B, H) tuples of 2 (planar / (r, z)) or 3 per-item arrays of the latest solve (magnetoelastic.stress_fields)."""
    B, H, _ = stress_fields(solver)
    return B, H


_DESCRIPTION = (
    'Force and torque on the selected body (its objects: an iron part, a magnet, a conductor) from the Maxwell stress '
    'T = H B - 1/2 (H . B) I of the fields just outside it, summed over its outer faces (S outward: F = sum T . S, '
    'M = sum r x (T . S)): the total of the magnetisation force and the Lorentz force on its currents, exact for a body '
    'surrounded by air whatever lies inside. {extra}Tensor meshes take the stress of the free cell beside each body '
    'face (cell-centre fields: first order in the cell size), element meshes the element mean beside each body edge / '
    "face; a face on the window edge or beside an infinite-element layer takes the body's own stress. Under model "
    'mirror planes the body joins its images; a body on a rotational sector cut joins all copies (only the axial '
    'force and the torque about the axis remain); moments about the reference point. Scalars <feature>_force_* / '
    '_torque_* (scalar outputs); evaluated on read from the latest solution.')
_STATIC_SUMMARY = ('Computes the magnetic force and torque on the selected objects, for example the pull of a magnet '
                   'on an iron part or the torque on a motor rotor.')
_AC_SUMMARY = ('Computes the time-averaged magnetic force and torque on the selected objects, for example the '
               'repulsion of a conducting plate above an alternating-current coil.')
_AC_TEXT = 'Time average of the peak phasors (1/2 Re(H B*)), the steady part of the force at twice the frequency. '


def magnetic_force_feature(dims, grids, ac=False):
    """The force_calculation FeatureType of a magnetic type running in dims (2 or 3) on grids."""
    return force_feature_type(dims, grids=grids, stress_fields=magnetic_force_fields,
                              summary=_AC_SUMMARY if ac else _STATIC_SUMMARY,
                              description=_DESCRIPTION.format(extra=_AC_TEXT if ac else ''))


MAGNETOSTATICS_FORCE_FEATURE = magnetic_force_feature(2, (TENSOR_MESH, TRIANGLE_MESH))
MAGNETOSTATICS_3D_FORCE_FEATURE = magnetic_force_feature(3, (TENSOR_MESH, TETRAHEDRON_MESH))
