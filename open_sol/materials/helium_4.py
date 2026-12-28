"""Library material HELIUM_4: superfluid liquid helium-4 at 1 K and saturated vapour pressure: permittivity, density,
speed of first sound and surface tension."""
from ._base import Material

HELIUM_4 = Material(
    name='helium_4',
    # J. J. Niemela and R. J. Donnelly, J. Low Temp. Phys. 98, 1 (1995): 1.057255 extrapolated to 0 K; n = 1.0282
    optical=dict(eps_r=1.0573),
    # no thermal dict: superfluid helium has no conductivity (heat flows with the normal fluid). rho and the first sound
    # stand here (all dicts merge): values of physics.superfluid.helium_data at 1 K, held to it by the self-test
    # library_film_data
    mechanical=dict(rho=145.12, sound_speed=237.8),
    electrical=dict(eps_dc=1.0573),
    film=dict(surface_tension=3.471e-4),
    description='Superfluid liquid helium-4 at 1 K and saturated vapour pressure (Donnelly and Barenghi, J. Phys. '
                'Chem. Ref. Data 27, 1217 (1998)). Below 1 K density, sound speed and permittivity change by less than '
                '0.2 % and the surface tension by 2 %; physics.superfluid.helium_data holds density, first sound and '
                'surface tension, and the superfluid fraction, entropy, specific and latent heat and vapour pressure, '
                'against temperature up to 2.17 K. Permittivity: the low-frequency dielectric constant, no dispersion, '
                'no absorption given (none measured was found; Niemela and Donnelly 1995); optical experiments quote '
                'n = 1.029 (eps 1.058). sound_speed is '
                'first sound, so pressure_acoustics takes the bulk liquid as a lossless fluid (second, third and '
                'fourth sound are other physics). Surface tension: scale of Iino, Suzuki and Ikushima 1985; other '
                'measurements are 6 % higher. No thermal conductivity, viscosity or specific heat set: they do not '
                'describe a superfluid.',
    summary='Superfluid helium-4 at 1 kelvin: refractive index 1.028, density, speed of sound and surface tension.\n\n'
            'For helium films and for sound in the bulk liquid. Heat transfer does not work with it: superfluid '
            'helium does not conduct heat like a solid.',
)
