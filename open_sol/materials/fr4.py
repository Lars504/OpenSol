"""Library materials FR4_BOARD_Z and FR4_BOARD_Y: orthotropic FR-4 glass-epoxy board, its thickness along z (3D models,
2D top views) or along y (2D cross-sections)."""
import numpy as np

from ._base import Material

# Falk et al., Frattura ed Integrita Strutturale 51, 541 (2020), Table 1, experimentally determined set, room
# temperature: in-plane and through-thickness Young's modulus [Pa], Poisson ratios nu_12 (in plane) and nu_13 (load in
# plane, contraction through the thickness), shear moduli [Pa], expansion [1/K]
_IN_PLANE, _THROUGH = 1.69e10, 7.4e9
_POISSON_IN_PLANE, _POISSON_THROUGH = 0.11, 0.39
_SHEAR_IN_PLANE, _SHEAR_THROUGH = 7.6e9, 3.3e9
_EXPANSION_IN_PLANE, _EXPANSION_THROUGH = 1.35e-5, 4.5e-5
_DENSITY = 1850.0


def _board(normal):
    """Mechanical dict (c_ij in Pa, alpha, density) of the board with its thickness along model axis `normal` (0 x, 1 y,
    2 z), from the compliance of the engineering constants."""
    youngs = [_THROUGH if axis == normal else _IN_PLANE for axis in range(3)]
    compliance = np.empty((3, 3))
    for i in range(3):
        for j in range(3):   # -nu_12 / E_1 in the plane, -nu_13 / E_1 between the plane and the thickness
            poisson = -1.0 if i == j else _POISSON_THROUGH if normal in (i, j) else _POISSON_IN_PLANE
            compliance[i, j] = -poisson / (youngs[i] if i == j else _IN_PLANE)
    stiffness = np.linalg.inv(compliance)
    values = {f'c{i + 1}{j + 1}': float(stiffness[i, j]) for i in range(3) for j in range(i, 3)}
    shears = {'c44': (1, 2), 'c55': (0, 2), 'c66': (0, 1)}
    values.update({name: _SHEAR_THROUGH if normal in pair else _SHEAR_IN_PLANE for name, pair in shears.items()})
    values.update({f'alpha_{name}': _EXPANSION_THROUGH if axis == normal else _EXPANSION_IN_PLANE
                   for axis, name in enumerate(('xx', 'yy', 'zz'))})
    return dict(values, rho=_DENSITY)


_DESCRIPTION = (
    'Orthotropic FR-4 (woven glass-epoxy printed circuit board) at room temperature with its thickness along {normal}; '
    'warp and fill directions taken as equal. The c_ij follow from the engineering constants (in plane 16.9 GPa, '
    'through the thickness 7.4 GPa, Poisson ratios 0.11 and 0.39, shear moduli 7.6 and 3.3 GPa) of the experimentally '
    'determined set in Falk et al., Frattura ed Integrita Strutturale 51, 541 (2020), Table 1, with alpha and density '
    'from there (the in-plane Poisson ratio and shear modulus were not rechecked in the paper). Boards differ by glass '
    'style, resin content and copper (another table gives 20.4 GPa in plane and 82e-6 1/K through the thickness). '
    'Valid below the glass transition of the resin; above it the through-thickness expansion rises steeply. No thermal '
    'conductivity set, for lack of a sourced specific heat: about 0.8 W/(m K) in plane and 0.3 W/(m K) '
    'through the laminate as commonly tabulated, much more in plane with copper planes. c_ij need a solid type that '
    'reads them (solid_mechanics; solid_mechanics_3d on tetrahedra); elsewhere set youngs_modulus. An isotropic '
    'strength criterion does not suit a laminate: no strength data.')
_SUMMARY = ('Circuit board FR-4 with its thickness along {normal}: direction-dependent stiffness and thermal expansion.'
            '\n\n{use}. No heat data: set the thermal conductivity, density and heat capacity of your board.')

FR4_BOARD_Z = Material(
    name='fr4_board_z', mechanical=_board(2), description=_DESCRIPTION.format(normal='z'),
    summary=_SUMMARY.format(normal='z', use='For 3D models of a board lying in the xy plane and 2D top views; for a 2D '
                                            "cross-section use 'fr4_board_y'"))
FR4_BOARD_Y = Material(
    name='fr4_board_y', mechanical=_board(1), description=_DESCRIPTION.format(normal='y'),
    summary=_SUMMARY.format(normal='y', use="For 2D cross-sections with the board's layers stacked along y; for 3D "
                                            "models of a board in the xy plane use 'fr4_board_z'"))
