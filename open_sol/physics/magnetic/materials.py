"""Material vocabulary of the magnetic physics (no cupy: the definitions import it): relative permeability arrays
(always), remanence and saturation arrays (magnetostatics, allocated only when a material sets them), the static
conductivity shared
with electric_currents and the magnetic loss mu_dc_loss (magnetic_fields_ac, allocated only when set); the
magnetostatics_3d vocabulary (mu_dc per axis incl. zz, three remanence components, J_s); magnetic_fields_transient's
(mu_dc, sigma_dc and the optional Jiles-Atherton arrays)."""
from .hysteresis import JA_PARAMETERS
from .magnet_law import MAGNET_ARRAYS

# mu_dc = 1 by default: every cell takes part in the solve (vacuum), unlike sigma_dc = 0 of electric_currents.
MAGNETIC_SCHEMA = {'mu_dc_xx': 1.0, 'mu_dc_yy': 1.0}

# Remanent flux density B_r [T] per in-plane component (axisymmetric: x = r, y = z) and the saturation polarisation J_s
# [T] of the B-H curve (magnetostatics stage 4, physics/magnetic/saturation.py); optional_material_schema arrays.
REMANENCE_ARRAYS = ('remanence_x', 'remanence_y')
SATURATION_ARRAY = 'saturation_polarization'
OPTIONAL_MAGNETIC_SCHEMA = {name: (0.0, (name,)) for name in (*REMANENCE_ARRAYS, SATURATION_ARRAY)}
# Tabulated B-H curve (a 'table' material property, no array): magnetostatics create hands each material region's
# rows to MagneticPhysics.add_bh_curve.
BH_CURVE_PROPERTY = 'bh_curve'

# magnetic_fields_ac: the electric_currents arrays sigma_dc_xx / _yy (same names and default, so a sigma_dc(heat_T)
# update reaches both) and the imaginary relative permeability (mu = mu_dc - j mu_dc_loss).
CONDUCTIVITY_ARRAYS = frozenset({'sigma_dc_xx', 'sigma_dc_yy'})
MAGNETIC_AC_SCHEMA = {**MAGNETIC_SCHEMA, 'sigma_dc_xx': 0.0, 'sigma_dc_yy': 0.0}
OPTIONAL_MAGNETIC_AC_SCHEMA = {'mu_dc_loss': (0.0, ('mu_dc_loss',))}

# Material property -> MaterialGrid arrays it writes (isotropic entries first, components override).
MAGNETIC_PROPERTY_ARRAYS = {
    'mu_dc': ('mu_dc_xx', 'mu_dc_yy'), 'mu_dc_xx': ('mu_dc_xx',), 'mu_dc_yy': ('mu_dc_yy',),
    'remanence_x': ('remanence_x',), 'remanence_y': ('remanence_y',),
    SATURATION_ARRAY: (SATURATION_ARRAY,),
    'mu_dc_loss': ('mu_dc_loss',),
    'sigma_dc': ('sigma_dc_xx', 'sigma_dc_yy'), 'sigma_dc_xx': ('sigma_dc_xx',), 'sigma_dc_yy': ('sigma_dc_yy',),
}

PERMEABILITY_ARRAYS = frozenset(MAGNETIC_SCHEMA)

# magnetostatics_3d: c = mu_dc per axis (no xx / yy swap: the scalar-potential flux is B itself), the three remanence
# components and J_s (optional, allocated only when a material sets one); isotropic mu_dc also writes mu_dc_zz there.
MAGNETIC_3D_SCHEMA = {'mu_dc_xx': 1.0, 'mu_dc_yy': 1.0, 'mu_dc_zz': 1.0}
REMANENCE_3D_ARRAYS = (*REMANENCE_ARRAYS, 'remanence_z')
OPTIONAL_MAGNETIC_3D_SCHEMA = {name: (0.0, (name,)) for name in (*REMANENCE_3D_ARRAYS, SATURATION_ARRAY)}
MAGNETIC_3D_PROPERTY_ARRAYS = {
    'mu_dc': ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz'), 'mu_dc_xx': ('mu_dc_xx',), 'mu_dc_yy': ('mu_dc_yy',),
    'mu_dc_zz': ('mu_dc_zz',), **{name: (name,) for name in (*REMANENCE_3D_ARRAYS, SATURATION_ARRAY)},
}
PERMEABILITY_3D_ARRAYS = frozenset(MAGNETIC_3D_SCHEMA)

# magnetic_fields_ac_3d: mu_dc and the electric_currents conductivity arrays per axis (a sigma_dc(heat_T) update
# reaches both), the imaginary permeability mu_dc_loss allocated only when set.
CONDUCTIVITY_3D_ARRAYS = frozenset({'sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz'})
MAGNETIC_AC_3D_SCHEMA = {**MAGNETIC_3D_SCHEMA, 'sigma_dc_xx': 0.0, 'sigma_dc_yy': 0.0, 'sigma_dc_zz': 0.0}
MAGNETIC_AC_3D_PROPERTY_ARRAYS = {
    'mu_dc': ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz'), 'mu_dc_xx': ('mu_dc_xx',), 'mu_dc_yy': ('mu_dc_yy',),
    'mu_dc_zz': ('mu_dc_zz',), 'mu_dc_loss': ('mu_dc_loss',),
    'sigma_dc': ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz'), 'sigma_dc_xx': ('sigma_dc_xx',),
    'sigma_dc_yy': ('sigma_dc_yy',), 'sigma_dc_zz': ('sigma_dc_zz',),
}

# magnetic_fields_transient: mu_dc (linear elements), the electric_currents conductivity arrays (eddy currents) and the
# optional arrays (allocated only when a material sets one): the Jiles-Atherton parameters of hysteresis.py (an element
# is hysteretic where ja_ms > 0, its mu_dc then unused), the remanence (linear magnets H = nu (B - B_r); beside ja_ms
# the shifted law H = H_JA(B - B_r)) and the saturation polarisation J_s of the single-valued curve (isotropic; the
# bh_curve table property also saturates, no array). Not J_s or bh_curve beside ja_ms or a remanence in one element.
MAGNETIC_TRANSIENT_SCHEMA = {**MAGNETIC_SCHEMA, 'sigma_dc_xx': 0.0, 'sigma_dc_yy': 0.0}
OPTIONAL_MAGNETIC_TRANSIENT_SCHEMA = {name: (0.0, (name,)) for name in (*JA_PARAMETERS, *REMANENCE_ARRAYS,
                                                                        SATURATION_ARRAY)}
MAGNETIC_TRANSIENT_PROPERTY_ARRAYS = {
    'mu_dc': ('mu_dc_xx', 'mu_dc_yy'), 'mu_dc_xx': ('mu_dc_xx',), 'mu_dc_yy': ('mu_dc_yy',),
    'sigma_dc': ('sigma_dc_xx', 'sigma_dc_yy'), 'sigma_dc_xx': ('sigma_dc_xx',), 'sigma_dc_yy': ('sigma_dc_yy',),
    **{name: (name,) for name in (*JA_PARAMETERS, *REMANENCE_ARRAYS, SATURATION_ARRAY)},
}
TRANSIENT_OPERATOR_ARRAYS = frozenset(MAGNETIC_TRANSIENT_SCHEMA)

# magnetic_fields_transient_3d: the magnetic_fields_ac_3d arrays (mu_dc and sigma_dc per axis) plus the optional J_s of
# the saturating curve (allocated only when a material sets one; isotropic: refused beside differing mu_dc axes), the
# optional Jiles-Atherton set (hysteretic where ja_ms > 0; not beside J_s or a bh_curve in one element) and the optional
# remanence of linear magnets (H = nu (B - B_r); not beside J_s, a bh_curve or ja_ms in one element).
MAGNETIC_TRANSIENT_3D_SCHEMA = dict(MAGNETIC_AC_3D_SCHEMA)
OPTIONAL_MAGNETIC_TRANSIENT_3D_SCHEMA = {name: (0.0, (name,))
                                         for name in (SATURATION_ARRAY, *JA_PARAMETERS, *REMANENCE_3D_ARRAYS)}
MAGNETIC_TRANSIENT_3D_PROPERTY_ARRAYS = {
    **{name: arrays for name, arrays in MAGNETIC_AC_3D_PROPERTY_ARRAYS.items() if name != 'mu_dc_loss'},
    SATURATION_ARRAY: (SATURATION_ARRAY,),
    **{name: (name,) for name in (*JA_PARAMETERS, *REMANENCE_3D_ARRAYS)},
}

# Nonlinear permanent magnets (magnet_law.py: knee, irreversible demagnetisation; an element follows it where
# magnet_coercivity > 0, beside its remanence), the initial Jiles-Atherton magnetisation M0 [A/m] (hysteretic elements;
# the model starts at H = 0, B = mu0 M0) and the E-J power-law superconductor of magnetic_fields_transient
# (superconductor.py: an element superconducts where sc_critical_current > 0). Optional arrays, allocated only when a
# material sets them; magnetostatics (triangles) and both transient types read the magnet set.
JA_INITIAL_ARRAYS = ('ja_initial_m_x', 'ja_initial_m_y')
JA_INITIAL_3D_ARRAYS = (*JA_INITIAL_ARRAYS, 'ja_initial_m_z')
SUPERCONDUCTOR_ARRAYS = ('sc_critical_current', 'sc_power_index', 'sc_critical_field', 'sc_kim_field')
OPTIONAL_MAGNETIC_SCHEMA.update({name: (0.0, (name,)) for name in MAGNET_ARRAYS})
MAGNETIC_PROPERTY_ARRAYS.update({name: (name,) for name in MAGNET_ARRAYS})
OPTIONAL_MAGNETIC_TRANSIENT_SCHEMA.update({name: (0.0, (name,)) for name in (*MAGNET_ARRAYS, *JA_INITIAL_ARRAYS,
                                                                            *SUPERCONDUCTOR_ARRAYS)})
MAGNETIC_TRANSIENT_PROPERTY_ARRAYS.update({name: (name,) for name in (*MAGNET_ARRAYS, *JA_INITIAL_ARRAYS,
                                                                      *SUPERCONDUCTOR_ARRAYS)})
OPTIONAL_MAGNETIC_TRANSIENT_3D_SCHEMA.update({name: (0.0, (name,)) for name in (*MAGNET_ARRAYS, *JA_INITIAL_3D_ARRAYS)})
MAGNETIC_TRANSIENT_3D_PROPERTY_ARRAYS.update({name: (name,) for name in (*MAGNET_ARRAYS, *JA_INITIAL_3D_ARRAYS)})
