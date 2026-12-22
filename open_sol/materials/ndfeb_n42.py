"""Library material NDFEB_N42: sintered NdFeB permanent magnet of grade N42 (recoil permeability, intrinsic coercivity
of the nonlinear magnet law, conductivity, Curie law data, thermal and elastic data); the remanence direction is the
model's."""
from ._base import Material


# Typical datasheet values of sintered N42 (several manufacturers' catalogues), representative, not grade-guaranteed:
# B_r 1.28-1.32 T (typ. 1.30 T, held in no property: remanence_x / _y carry the model's direction), H_cB >= 923 kA/m,
# H_cJ >= 955 kA/m (12 kOe; typ. ~1.0e6 A/m), (BH)max 318-342 kJ/m^3, recoil permeability 1.03-1.10, resistivity
# 1.4-1.6 uOhm m, density 7.4-7.6 g/cm^3, thermal conductivity 6-9 W/(m K), specific heat 350-500 J/(kg K), Young's
# modulus 150-160 GPa, Poisson ratio ~0.24, Curie temperature 310-320 C, alpha(B_r) -0.11 .. -0.12 %/K,
# alpha(H_cJ) -0.55 .. -0.65 %/K (20-100 C), maximum working temperature ~80 C (N grades).
NDFEB_N42 = Material(
    name='ndfeb_n42',
    # mu_dc: the recoil permeability; magnet_coercivity: H_cJ of the nonlinear magnet law (0 on the material: linear)
    magnetic=dict(mu_dc=1.05, magnet_coercivity=1.0e6, curie_temperature=583.0,
                  remanence_temperature_coefficient=-0.0012, coercivity_temperature_coefficient=-0.006),
    electrical=dict(sigma_dc=6.7e5),
    thermal=dict(k=8.0, rho=7500.0, cp_=450.0),
    mechanical=dict(youngs_modulus=1.6e11, poisson_ratio=0.24),
    description='Sintered NdFeB permanent magnet, grade N42 (Nd2Fe14B, the strongest common magnet class of motors, '
                'actuators and sensors), at 20 C. All values are typical datasheet values, representative of the '
                'grade, not guaranteed by it (a grade fixes minimum B_r and H_cJ only). The remanence is held in no '
                'property, because its direction is the model\'s: set remanence_x / remanence_y (magnitude ~1.30 T, '
                'range 1.28-1.32 T; e.g. B_r*x/hypot(x, y) and B_r*y/hypot(x, y) for a ring magnetised radially '
                'about the origin); without them the magnet-law check fails. mu_dc is the recoil permeability '
                '(isotropic here; across the easy axis it is slightly higher). magnet_coercivity is the intrinsic '
                'coercivity H_cJ of the nonlinear magnet law (triangle magnetostatics, tetrahedral '
                'magnetostatics_3d, magnetic_fields_transient, magnetic_fields_transient_3d); tensor-mesh '
                'magnetostatics and the periodic steady-state study refuse '
                'it, the other magnetic types run the magnet linear (validation warns): set magnet_coercivity 0 on '
                'the material for a linear magnet. sigma_dc '
                'makes the magnet an eddy-current region in the AC / transient types (set 0 to ignore magnet eddy '
                'currents); in a planar model a plain conducting region may carry a net current (conductors joined '
                'at infinity), so a segmented magnet is a solid_conductor of net current 0. Curie law '
                '(heat_magnetic_curie only): curie_temperature, remanence_ / coercivity_temperature_coefficient '
                '(alpha_Br, alpha_Hc; linear fits valid ~20-150 C, the grade works up to ~80 C: hotter magnets '
                'lose magnetisation irreversibly beyond what the knee models). Thermal expansion is anisotropic '
                '(~+5e-6 /K along the easy axis, ~-1e-6 /K across it): not set. Thermal and elastic values are '
                'typical, unverified.',
    summary='Sintered neodymium magnet, grade N42: recoil permeability, demagnetisation (coercivity), conductivity, '
            'temperature coefficients, heat and elastic data.\n\n'
            'Set the magnetisation direction yourself (Remanence along x / y, about 1.3 T in size). Typical '
            'datasheet values, not guaranteed by the grade.',
)
