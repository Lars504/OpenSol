"""Model-layer pieces of the stress effects of drift_diffusion (laws: stress_effects; coupling:
coupling/definitions_semiconductor_stress): the material constants, the source slots and the validation of constants
nothing reads. Every constant is a required input without a default; quoted values name their source."""
from ...model.definition_helpers import evaluates_to
from ...model.schema import Issue
from .stress_effects import (BAND_EDGE_SHIFT_SLOT, MOBILITY_CHANGE_SLOT, POLARIZATION_SLOT, STRESS_ARRAYS,
                             STRESS_COUPLING)

_READ = f'Read by the coupling {STRESS_COUPLING} alone'
_BANDS = f'{_READ} (band_edges), which needs all five deformation potentials in every semiconductor material; 0 ' \
         'leaves a term out. '
_MOBILITY = f'{_READ} (mobility), which needs the six pi values in every semiconductor material; 0 leaves a term ' \
            'out. ' \
            "Delta rho_ij / rho0 = pi_ijkl sigma_kl in cube axes (Smith's convention, shear stress not doubled). "
_POLAR = f'{_READ} (polarization): a material that sets one of the four polarization constants must set all four ' \
         '(0 leaves a term out); a material that sets none is not polar. '
_SMITH = 'Lightly doped silicon near room temperature (Smith, Phys. Rev. 94, 42, 1954), in 1e-11 1/Pa: '
_PI_LIMITS = ' The coefficients fall with doping and temperature: give values for the doping at hand.'
_VANDERBILT = 'Bernardini, Fiorentini and Vanderbilt, Phys. Rev. B 56, R10024 (1997)'

# (name, label, unit, help, tip)
STRESS_PROPERTIES = (
    ('deformation_xi_d', 'Valley shift by volume change', 'eV',
     f'{_BANDS}Conduction valleys along the cube axes: dE_a = Xi_d (e_xx + e_yy + e_zz) + Xi_u e_aa. Silicon: 1.1 '
     '(Fischetti and Laux, J. Appl. Phys. 80, 2234, 1996); published values run from -10.7 to 1.1, so check that the '
     'pair Xi_d, Xi_u comes from one source.',
     'Shift of the conduction band edge per unit of relative volume change. Silicon: about 1.1, but published values '
     'differ widely.'),
    ('deformation_xi_u', 'Valley shift along the valley axis', 'eV',
     f'{_BANDS}The uniaxial potential Xi_u of the valley pair along the strained cube axis: it splits the six valleys. '
     'Silicon: 10.5 (Fischetti and Laux 1996; published 7.3 to 10.5). A material with one valley at k = 0 (GaAs, '
     'nitrides): 0, with its volume potential as deformation_xi_d. The valleys of germanium lie along [111]: not '
     'covered.',
     'How strongly strain along a crystal axis moves the conduction valley on that axis. Silicon: about 10; zero for '
     'a material with a single valley, such as gallium arsenide.'),
    ('deformation_a_v', 'Valence band shift by volume change', 'eV',
     f'{_BANDS}The hydrostatic potential of the valence bands, here with dE_v = + a_v (e_xx + e_yy + e_zz): positive '
     'raises E_v in an expanded crystal (some authors use the opposite sign). Silicon: about 2 (Fischetti and Laux '
     '1996).',
     'Shift of the valence band edge per unit of relative volume change; positive moves it up when the crystal '
     'expands. Silicon: about 2.'),
    ('deformation_b', 'Valence band splitting, cube axes', 'eV',
     f'{_BANDS}The Bir-Pikus potential b: strain along a cube axis splits heavy and light holes by 2 |b (e_zz - '
     'e_xx)|. '
     'Silicon: -2.10 +- 0.10 (listed in arXiv 2510.09252). The sign does not enter.',
     'How strongly strain along a crystal axis separates heavy and light holes. Silicon: about -2.1.'),
    ('deformation_d', 'Valence band splitting, shear', 'eV',
     f'{_BANDS}The Bir-Pikus potential d: a shear strain e_xy (tensor component, cube axes) splits heavy and light '
     'holes by 2 |d e_xy|. Silicon: -4.88 +- 0.19 (arXiv 2510.09252). The sign does not enter.',
     'How strongly a shear of the crystal cube separates heavy and light holes. Silicon: about -4.9.'),
    ('pi_11_n', 'Electron piezoresistance, along the stress', '1/Pa',
     f'{_MOBILITY}{_SMITH}-102.2 for electrons.{_PI_LIMITS}',
     'Relative change of the electron resistivity per pascal, current along the stress and a cube axis. '
     'Silicon: -102e-11.'),
    ('pi_12_n', 'Electron piezoresistance, across the stress', '1/Pa',
     f'{_MOBILITY}{_SMITH}53.4 for electrons.{_PI_LIMITS}',
     'As above with the current across the stress. Silicon: 53e-11.'),
    ('pi_44_n', 'Electron piezoresistance, shear', '1/Pa',
     f'{_MOBILITY}{_SMITH}-13.6 for electrons.{_PI_LIMITS}',
     'Change of the electron resistivity by shear stress in the cube axes. Silicon: -13.6e-11.'),
    ('pi_11_p', 'Hole piezoresistance, along the stress', '1/Pa',
     f'{_MOBILITY}{_SMITH}6.6 for holes.{_PI_LIMITS}',
     'Relative change of the hole resistivity per pascal, current along the stress and a cube axis. Silicon: 6.6e-11.'),
    ('pi_12_p', 'Hole piezoresistance, across the stress', '1/Pa',
     f'{_MOBILITY}{_SMITH}-1.1 for holes.{_PI_LIMITS}',
     'As above with the current across the stress. Silicon: -1.1e-11.'),
    ('pi_44_p', 'Hole piezoresistance, shear', '1/Pa',
     f'{_MOBILITY}{_SMITH}138.1 for holes.{_PI_LIMITS}',
     'Change of the hole resistivity by shear stress in the cube axes; the large one in silicon, 138e-11: it makes '
     'compression along [110] speed up holes.'),
    ('polarization_spontaneous', 'Spontaneous polarisation', 'C/m^2',
     f'{_POLAR}P_sp along the c axis [0001] (out of the metal face, Ga or Al), negative when it points to the other '
     f'side: GaN -0.029, AlN -0.081, InN -0.032 ({_VANDERBILT}). Take P_sp and e31, e33 from one source: the '
     "'proper' and 'improper' constants differ by about P_sp.",
     'Built-in polarisation of the unstrained crystal along its c axis. Gallium nitride: -0.029, aluminium nitride: '
     '-0.081.'),
    ('polarization_e31', 'Piezoelectric constant e31', 'C/m^2',
     f'{_POLAR}P_3 = P_sp + e31 (e_11 + e_22) + e33 e_33, axis 3 = c. Not the properties of the piezoelectric solid, '
     'which computes its own field.',
     'Polarisation along the c axis per unit of strain across it. Negative in nitrides.'),
    ('polarization_e33', 'Piezoelectric constant e33', 'C/m^2',
     f'{_POLAR}P_3 = P_sp + e31 (e_11 + e_22) + e33 e_33, axis 3 = c.',
     'Polarisation along the c axis per unit of strain along it. Positive in nitrides.'),
    ('polarization_e15', 'Piezoelectric constant e15', 'C/m^2',
     f'{_POLAR}P_1 = 2 e15 e_13, P_2 = 2 e15 e_23 (tensor shear strains), axis 3 = c.',
     'Polarisation across the c axis per unit of shear strain; matters at edges and for a tilted crystal.'),
)

_WRITTEN = (f'written by {STRESS_COUPLING}; planar triangle meshes, constant during a carrier transient (no output '
            'field).')
STRESS_SLOT_DOCS = {
    BAND_EDGE_SHIFT_SLOT: ('eV', f'Shifts dE_c, dE_v of the band edges per element, {_WRITTEN}'),
    MOBILITY_CHANGE_SLOT: ('1', 'Mobility over its unstrained value per element (xx, yy, xy of the electrons, then the '
                                f'holes), {_WRITTEN}'),
    POLARIZATION_SLOT: ('C/m^2', f'Polarisation P_x, P_y per element, its bound charge -div P enters Poisson; '
                                 f'{_WRITTEN}'),
}


def stress_constant_issues(vctx, path):
    """Warning per material whose own properties (not a library entry's) set a non-zero stress constant while no enabled
    solid_semiconductor_stress coupling reads it."""
    if any(coupling.enabled and coupling.type == STRESS_COUPLING for coupling in vctx.spec.couplings):
        return []
    issues = []
    for material in vctx.spec.materials:
        properties = material.properties if isinstance(material.properties, dict) else {}
        names = [name for name in STRESS_ARRAYS
                 if evaluates_to(properties.get(name), vctx.parameters, lambda number: number != 0.0)]
        if names:
            issues.append(Issue('warning', path, f"material '{material.name}' sets {', '.join(names)}, but no "
                                                 f'{STRESS_COUPLING} coupling is enabled: they are ignored (add the '
                                                 'coupling from a solid mechanics physics)'))
    return issues
