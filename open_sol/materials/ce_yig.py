"""Library material CE_YIG: cerium-substituted yttrium iron garnet (Ce:YIG) films at 1.55 um, the magneto-optic garnet
of integrated optical isolators (index and loss; its gyration in the description)."""
from ._base import Material


CE_YIG = Material(
    name='ce_yig',
    # n = 2.22, film loss ~40 dB/cm: sigma_e = 2 n kappa omega eps0 with kappa = alpha lambda / (4 pi)
    optical=dict(eps_r=4.93, sigma_e=5.4),
    thermal=dict(k=6.0, rho=5200.0, cp_=570.0),
    description='Polycrystalline Ce:YIG (Ce1Y2Fe5O12) film, sputtered or pulsed-laser deposited on silicon or '
                'silicon nitride and saturated by a small in-plane field. The gyration is not set (the magnetisation '
                'direction is the model\'s): set g yourself, |g| ~ 0.009 from theta_F ~ -4500 deg/cm (g = theta_F '
                'lambda n / pi in magnitude, theta_F in rad/m; films ~ -2000 to -6000 deg/cm, Onbasli et al., Sci. '
                'Rep. 6, 23640 (2016) about -5800 deg/cm, i.e. |g| ~ 0.011; g changes sign with the magnetisation), '
                'as gyration_z (em_fdfd_hz, magnetisation out of plane), gyration_x / gyration_y (em_modes, '
                'transverse magnetisation) or any of the three (em_fdfd_3d on tetrahedra). Loss ~40 dB/cm as '
                'sigma_e (films ~20-60 dB/cm; an ion-beam sputtered film 32 dB/cm, ACS Appl. '
                'Opt. Mater. 3, 2923 (2025)). Index 2.22 (2.21 in recent films). Typical values of '
                'the isolator literature (Bi et al., Nat. Photonics 5, 758 (2011); Zhang et al., Optica 6, 473 '
                '(2019)); film values depend on the cerium content and the growth. Thermal data rough (YIG bulk).',
    summary='Cerium-doped yttrium iron garnet film at 1550 nm, the magneto-optic material of on-chip optical '
            'isolators: refractive index 2.22 and some loss. Set its magneto-optic strength (gyration) yourself, '
            'about 0.009, along the magnetisation direction of your device.',
)
