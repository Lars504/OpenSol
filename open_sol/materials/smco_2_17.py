"""Library material SMCO_2_17: sintered Sm2Co17 permanent magnet of a high-coercivity 28-30 MGOe grade (recoil
permeability, intrinsic coercivity of the nonlinear magnet law, conductivity, Curie law data, thermal data); the
remanence direction is the model's."""
from ._base import Material


# Typical datasheet values of sintered Sm2Co17 grades of (BH)max 28-30 MGOe with H_cJ >= 25 kOe (several
# manufacturers' catalogues), representative, not grade-guaranteed: B_r 1.03-1.10 T (typ. 1.07 T, held in no property:
# remanence_x / _y carry the model's direction), H_cB 760-820 kA/m, H_cJ >= 1990 kA/m (typ. ~2.0e6 A/m), (BH)max
# 207-231 kJ/m^3, recoil permeability 1.03-1.05, resistivity 0.75-0.90 uOhm m, density 8.3-8.4 g/cm^3, thermal
# conductivity ~10 W/(m K), specific heat ~370 J/(kg K), Curie temperature 800-850 C, alpha(B_r) -0.03 .. -0.035 %/K,
# alpha(H_cJ) -0.2 .. -0.3 %/K (20-150 C), maximum working temperature ~300-350 C.
SMCO_2_17 = Material(
    name='smco_2_17',
    # mu_dc: the recoil permeability; magnet_coercivity: H_cJ of the nonlinear magnet law (0 on the material: linear)
    magnetic=dict(mu_dc=1.04, magnet_coercivity=2.0e6, curie_temperature=1100.0,
                  remanence_temperature_coefficient=-0.00035, coercivity_temperature_coefficient=-0.0025),
    electrical=dict(sigma_dc=1.2e6),
    thermal=dict(k=10.0, rho=8400.0, cp_=370.0),
    description='Sintered Sm2Co17 (samarium-cobalt 2:17) permanent magnet of a high-coercivity 28-30 MGOe grade, the '
                'magnet of hot or temperature-stable machines and sensors, at 20 C. All values are typical datasheet '
                'values, representative of the class, not guaranteed by a grade (a grade fixes minimum B_r and H_cJ '
                'only). The remanence is held in no property, because its direction is the model\'s: set '
                'remanence_x / remanence_y (magnitude ~1.07 T, range 1.03-1.10 T); without them the magnet-law '
                'check fails. mu_dc is the recoil permeability (isotropic here). magnet_coercivity is the intrinsic '
                'coercivity H_cJ of the nonlinear magnet law (triangle magnetostatics, tetrahedral '
                'magnetostatics_3d, magnetic_fields_transient, magnetic_fields_transient_3d); tensor-mesh '
                'magnetostatics and the periodic steady-state study refuse '
                'it, the other magnetic types run the magnet linear (validation warns): set magnet_coercivity 0 on '
                'the material for a linear magnet. sigma_dc makes the magnet an eddy-current region in the AC / '
                'transient types (set 0 '
                'to ignore magnet eddy currents); in a planar model a plain conducting region may carry a net current '
                '(conductors joined at infinity), so a segmented magnet is a solid_conductor of net current 0. Curie '
                'law (heat_magnetic_curie only): curie_temperature, remanence_ / coercivity_temperature_coefficient '
                '(alpha_Br, alpha_Hc; linear fits valid ~20-150 C, usable to ~300 C). Thermal expansion is '
                'anisotropic (~+8e-6 /K along the easy axis, ~+11e-6 /K across it) and the material brittle: no '
                'thermal expansion and no elastic data. Thermal values are typical, unverified.',
    summary='Samarium-cobalt magnet (Sm2Co17, high coercivity): recoil permeability, demagnetisation (coercivity), '
            'conductivity, temperature coefficients and heat data.\n\n'
            'Set the magnetisation direction yourself (Remanence along x / y, about 1.07 T in size). Weaker than '
            'neodymium but far more stable when hot. Typical datasheet values, not guaranteed by the grade.',
)
