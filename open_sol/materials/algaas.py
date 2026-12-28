"""Library material AL30_GA70_AS: the alloy Al(0.3)Ga(0.7)As at 1.55 um from the Afromowitz 1974 model
(index_formulas.afromowitz_algaas, any direct-gap composition), with its static permittivity."""
from ._base import Material
from .index_formulas import afromowitz_algaas

AL30_GA70_AS_FRACTION = 0.3
AL30_GA70_AS_INDEX = afromowitz_algaas(AL30_GA70_AS_FRACTION)

AL30_GA70_AS = Material(
    name='al30_ga70_as',
    optical=dict(eps_r=AL30_GA70_AS_INDEX.permittivity()),   # n = 3.2250 at 1.55 um
    # static permittivity 12.90 - 2.84 x (Ioffe semiconductor database)
    electrical=dict(eps_dc=round(12.90 - 2.84 * AL30_GA70_AS_FRACTION, 2)),
    description='Al(0.3)Ga(0.7)As (30 % AlAs), the usual cladding / barrier alloy of GaAs devices, at 1.55 um, '
                'no measured absorption was found (set sigma_e for your sample); direct gap about 1.83 eV, '
                'transparent above about 0.7 um. eps_r from the Afromowitz 1974 '
                'modified single-oscillator model (room temperature; a simple model: at x = 0 it reads 0.2 % above '
                'the Skauli GaAs formula of library gallium_arsenide, so an index step between this entry and '
                'gallium_arsenide carries that offset; for a precise step take both layers from the same model or '
                'from measurements). Other compositions (0 <= x <= 0.45) and wavelengths: '
                'materials.index_formulas.afromowitz_algaas(x).permittivity(lambda), used between 0.5 eV (2.48 um) '
                'and 50 meV below the gap (refused outside). No table. eps_dc = 12.90 - 2.84 x (Ioffe). No thermal, '
                'elastic or drift-diffusion data.',
    summary='Aluminium gallium arsenide with 30 % aluminium, the cladding of gallium arsenide lasers and waveguides, '
            'at 1550 nm: refractive index 3.225, its absorption not known here.',
)
