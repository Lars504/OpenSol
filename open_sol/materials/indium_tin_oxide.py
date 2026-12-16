"""Library material INDIUM_TIN_OXIDE: a representative sputtered ITO film as one Drude pole (free carriers, epsilon-
near-zero near 1.24 um) with its DC conductivity; film properties are process-dependent."""
from ._base import Material
from ..physics.em.materials import DrudePole

# Drude pole from typical degenerate-ITO parameters, not a fit to one sample: N = 1.0e27 1/m^3 (1e21 cm^-3),
# effective mass m* = 0.35 m_e, mobility mu = 30 cm^2/(V s), eps_inf = 3.9:
# omega_p = sqrt(N e^2 / (eps0 m*)) = 3.0155e15 rad/s, gamma = e / (m* mu) = 1.6751e14 rad/s;
# sigma_dc = N e mu = eps0 omega_p^2 / gamma = 4.807e5 S/m (resistivity 2.1e-4 Ohm cm)
INDIUM_TIN_OXIDE = Material(
    name='indium_tin_oxide',
    em=DrudePole(omega_p=3.0155e15, gamma=1.6751e14, eps_inf=3.9),
    electrical=dict(sigma_dc=4.807e5),
    description='Indium tin oxide (ITO), a degenerate transparent conducting oxide, as one free-carrier Drude pole: '
                'eps(1.55 um) about -2.14 - 0.83j, epsilon-near-zero (Re eps = 0) at 1.24 um, eps about 3.26 - 0.03j '
                '(n ~ 1.81) at 500 nm. A representative film, NOT a fit to one sample: the pole follows from typical '
                'parameters (carrier density 1e21 cm^-3, effective mass 0.35 m_e, mobility 30 cm^2/(V s), eps_inf '
                '3.9); real films span carrier densities ~1e20-1.5e21 cm^-3 (deposition, oxygen, anneal), which moves '
                'the zero crossing from ~1.1 um to beyond 2 um, and mobilities 10-50 cm^2/(V s). Fit omega_p, gamma '
                'and eps_inf to an ellipsometry measurement of your film. The interband (UV, below ~0.4 um) '
                'absorption is not modelled: valid about 0.4-2.5 um. sigma_dc = N e mu (= eps0 omega_p^2 / gamma, '
                'the DC limit of the pole; polycrystalline films often conduct less than their optical mobility '
                'implies). No thermal or elastic data.',
    summary='Indium tin oxide, a transparent electrode film. Its optical model is a typical film: transparent in the '
            'visible, metal-like beyond about 1240 nm.\n\n'
            'Real films vary strongly with how they are made: fit the optical model to a measurement of your film.',
)
