"""Material vocabulary of the magnetic physics (no cupy: the definitions import it): relative permeability arrays
(always), remanence and saturation arrays (magnetostatics, allocated only when a material sets them), the static
conductivity shared
with electric_currents and the magnetic loss mu_dc_loss (magnetic_fields_ac, allocated only when set); the
magnetostatics_3d vocabulary (mu_dc per axis incl. zz, three remanence components, J_s); magnetic_fields_transient's
(mu_dc, sigma_dc and the optional Jiles-Atherton arrays)."""
import numpy as np

from ...core.model_check import ERROR
from .hysteresis import JA_PARAMETERS
from .london import LONDON_ARRAY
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
# Merge directive (bool material property, no array; = materials TABLE_KINDS['B-H'].opt_out_property, a literal on
# both sides like bh_curve): False drops the B-H table of the material's library entry in the library merge
# (materials.effective_material_data), so no consumer sees it in merged properties.
USE_LIBRARY_CURVE_PROPERTY = 'use_library_curve'

# magnetic_fields_ac: the electric_currents arrays sigma_dc_xx / _yy (same names and default, so a sigma_dc(heat_T)
# update reaches both) and the imaginary relative permeability (mu = mu_dc - j mu_dc_loss); the electrostatics
# permittivity arrays eps_dc_xx / _yy (same names and default 1; read only with the setting displacement_current, then
# allocated when a material sets eps_dc; displacement.py); the London depth [m] of a superconductor (0: none; read only
# with the setting superconductivity; london.py).
CONDUCTIVITY_ARRAYS = frozenset({'sigma_dc_xx', 'sigma_dc_yy'})
PERMITTIVITY_ARRAYS = ('eps_dc_xx', 'eps_dc_yy')
MAGNETIC_AC_SCHEMA = {**MAGNETIC_SCHEMA, 'sigma_dc_xx': 0.0, 'sigma_dc_yy': 0.0}
OPTIONAL_MAGNETIC_AC_SCHEMA = {**{name: (0.0, (name,)) for name in ('mu_dc_loss', LONDON_ARRAY)},
                               **{name: (1.0, ('eps_dc',)) for name in PERMITTIVITY_ARRAYS}}

# Material property -> MaterialGrid arrays it writes (isotropic entries first, components override).
MAGNETIC_PROPERTY_ARRAYS = {
    'mu_dc': ('mu_dc_xx', 'mu_dc_yy'), 'mu_dc_xx': ('mu_dc_xx',), 'mu_dc_yy': ('mu_dc_yy',),
    'remanence_x': ('remanence_x',), 'remanence_y': ('remanence_y',),
    SATURATION_ARRAY: (SATURATION_ARRAY,),
    'mu_dc_loss': ('mu_dc_loss',),
    'sigma_dc': ('sigma_dc_xx', 'sigma_dc_yy'), 'sigma_dc_xx': ('sigma_dc_xx',), 'sigma_dc_yy': ('sigma_dc_yy',),
    'eps_dc': PERMITTIVITY_ARRAYS,
}

PERMEABILITY_ARRAYS = frozenset(MAGNETIC_SCHEMA)

# Regions the models take as vacuum (the infinite-element layer, a litz winding): |mu_dc - 1| up to NEAR_VACUUM (1e-3
# with room for the float32 rounding of a stored 1.001; copper, aluminium, air) runs with a warning, more is refused
# unless model_check is overridden.
NEAR_VACUUM = 1.0001e-3
# soft range of the mu_dc_loss Param (definition_ac) and check_magnetic_loss: what an overridden negative value gives
NEGATIVE_LOSS_CONSEQUENCE = ('a negative magnetic loss is computed as gain: the material feeds energy into the field, '
                             'magnetic_loss and q_magnetic turn negative and a resistance may too')
_LAYER_VACUUM = 1e-9     # |mu_r - 1| (and mu_dc_loss) taken as exact vacuum: infinite-element layer
_WINDING_VACUUM = 1e-6   # and litz winding


def _vacuum_deviation(mu_r, exact):
    """(largest |Re mu_r - 1|, 0.0 within `exact`; whether that is small: up to NEAR_VACUUM and no loss part above
    `exact`) of real or complex relative permeabilities (non-finite: not small)."""
    mu_r = np.asarray(mu_r)
    deviation = float(np.abs(mu_r.real - 1.0).max(initial=0.0))
    small = deviation <= NEAR_VACUUM and float(np.abs(mu_r.imag).max(initial=0.0)) <= exact
    return 0.0 if deviation <= exact else deviation, small


def check_vacuum_layer(mu_r, label, check, external_field=False) -> None:
    """The infinite-element layer's relative permeabilities (complex: with mu_dc_loss) are vacuum's: up to NEAR_VACUUM
    a warning (check: core.model_check.ModelCheck), beyond it or with a loss an overridable refusal. external_field: the
    caller's applied field takes the exterior as vacuum while its layer takes mu_r, so the refusal is final then."""
    deviation, small = _vacuum_deviation(mu_r, _LAYER_VACUUM)
    if not small:
        loss = ', no mu_dc_loss' if np.iscomplexobj(mu_r) else ''
        message = (f'{label}: the infinite-element layer must be vacuum / air (mu_dc = 1 within 1e-3{loss}): it '
                   'represents the unbounded exterior; put magnetic materials inside it')
        if external_field:
            raise ValueError(f'{message} (the external field is applied as in vacuum at infinity)')
        if not np.isfinite(mu_r).all():
            raise ValueError(f'{message}; it holds a non-finite permeability')
        check.refuse(message, 'the exterior is computed as an unbounded medium of this permeability (the transient on '
                              'triangles and the H formulations: as vacuum all the same), so the field far away, the '
                              'energy and the inductances are not those of a device in air',
                     key=f'{label}: mu_dc of the infinite-element layer')
    elif deviation:
        check.warn(f'{label}: mu_dc of the infinite-element layer is up to {deviation:.2g} off 1',
                   'the layer represents the unbounded exterior (vacuum), whose field and energy are then off by about '
                   'that relative amount', key=f'{label}: mu_dc of the infinite-element layer')


def check_vacuum_winding(mu_r, label, check) -> None:
    """check_vacuum_layer's rule for the relative permeabilities of a litz winding: up to NEAR_VACUUM the winding is
    computed as vacuum (its reluctivity is replaced by the proximity model's) with a warning, beyond it too once the
    refusal is overridden."""
    deviation, small = _vacuum_deviation(mu_r, _WINDING_VACUUM)
    if not small:
        loss = ', no mu_dc_loss' if np.iscomplexobj(mu_r) else ''
        message = (f'{label}: the winding must be non-magnetic (mu_dc = 1 within 1e-3{loss}): the strands sit in '
                   'vacuum in the proximity model')
        if not np.isfinite(mu_r).all():
            raise ValueError(f'{message}; it holds a non-finite permeability')
        check.refuse(message, "the winding's permeability (and magnetic loss) is ignored: its field, inductance, skin "
                              'and proximity loss are those of non-magnetic strands',
                     key=f'{label}: mu_dc of the winding')
    elif deviation:
        check.warn(f'{label}: mu_dc of the winding is up to {deviation:.2g} off 1',
                   'the proximity model has the strands in vacuum, so the deviation is ignored: the field in the '
                   'winding is off by about that relative amount', key=f'{label}: mu_dc of the winding')


def check_magnetic_loss(mu_dc_loss, label, check) -> None:
    """mu_dc_loss of the solved items: finite (ValueError), >= 0 or (check overridden) a gain. The soft range of the
    material Param reports an overridden gain, so it is not reported again here."""
    if not np.isfinite(mu_dc_loss).all():
        raise ValueError(f'{label}: mu_dc_loss must be finite wherever the field is solved')
    if check.level == ERROR and (np.asarray(mu_dc_loss) < 0.0).any():
        check.refuse(f'{label}: mu_dc_loss must be >= 0 wherever the field is solved', NEGATIVE_LOSS_CONSEQUENCE)


def check_conductivity(sigma, label, check) -> None:
    """sigma_dc of the solved items of a time-harmonic 2D solve: finite (ValueError), >= 0 or, overridden, a gain."""
    if not np.isfinite(sigma).all():
        raise ValueError(f'{label}: sigma_dc must be finite wherever the field is solved')
    if (np.asarray(sigma) < 0.0).any():
        check.refuse(f'{label}: sigma_dc must be >= 0 wherever the field is solved',
                     'a negative conductivity is computed as gain: its currents feed energy into the field and '
                     'eddy_loss turns negative there', key=f'{label}: negative sigma_dc')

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
# reaches both), the imaginary permeability mu_dc_loss allocated only when set, the permittivity per axis (setting
# displacement_current, feature winding_capacitance) allocated only when a material sets eps_dc.
CONDUCTIVITY_3D_ARRAYS = frozenset({'sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz'})
PERMITTIVITY_3D_ARRAYS = (*PERMITTIVITY_ARRAYS, 'eps_dc_zz')
MAGNETIC_AC_3D_SCHEMA = {**MAGNETIC_3D_SCHEMA, 'sigma_dc_xx': 0.0, 'sigma_dc_yy': 0.0, 'sigma_dc_zz': 0.0}
MAGNETIC_AC_3D_PROPERTY_ARRAYS = {
    'mu_dc': ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz'), 'mu_dc_xx': ('mu_dc_xx',), 'mu_dc_yy': ('mu_dc_yy',),
    'mu_dc_zz': ('mu_dc_zz',), 'mu_dc_loss': ('mu_dc_loss',),
    'sigma_dc': ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz'), 'sigma_dc_xx': ('sigma_dc_xx',),
    'sigma_dc_yy': ('sigma_dc_yy',), 'sigma_dc_zz': ('sigma_dc_zz',), 'eps_dc': PERMITTIVITY_3D_ARRAYS,
}
OPTIONAL_PERMITTIVITY_3D_SCHEMA = {name: (1.0, ('eps_dc',)) for name in PERMITTIVITY_3D_ARRAYS}

# magnetic_fields_transient: mu_dc (linear elements), the electric_currents conductivity arrays (eddy currents) and the
# optional arrays (allocated only when a material sets one): the Jiles-Atherton parameters of hysteresis.py (an element
# is hysteretic where ja_ms > 0, its mu_dc then unused), the remanence (linear magnets H = nu (B - B_r); beside ja_ms
# the shifted law H = H_JA(B - B_r)) and the saturation polarisation J_s of the single-valued curve (isotropic; the
# bh_curve table property also saturates, no array). Not J_s or bh_curve beside ja_ms or a remanence in one element.
# The permittivity eps_dc_xx / _yy as magnetic_fields_ac's (read only with the setting displacement_current).
MAGNETIC_TRANSIENT_SCHEMA = {**MAGNETIC_SCHEMA, 'sigma_dc_xx': 0.0, 'sigma_dc_yy': 0.0}
OPTIONAL_MAGNETIC_TRANSIENT_SCHEMA = {**{name: (0.0, (name,)) for name in (*JA_PARAMETERS, *REMANENCE_ARRAYS,
                                                                           SATURATION_ARRAY)},
                                      **{name: (1.0, ('eps_dc',)) for name in PERMITTIVITY_ARRAYS}}
MAGNETIC_TRANSIENT_PROPERTY_ARRAYS = {
    'mu_dc': ('mu_dc_xx', 'mu_dc_yy'), 'mu_dc_xx': ('mu_dc_xx',), 'mu_dc_yy': ('mu_dc_yy',),
    'sigma_dc': ('sigma_dc_xx', 'sigma_dc_yy'), 'sigma_dc_xx': ('sigma_dc_xx',), 'sigma_dc_yy': ('sigma_dc_yy',),
    **{name: (name,) for name in (*JA_PARAMETERS, *REMANENCE_ARRAYS, SATURATION_ARRAY)},
    'eps_dc': PERMITTIVITY_ARRAYS,
}
TRANSIENT_OPERATOR_ARRAYS = frozenset(MAGNETIC_TRANSIENT_SCHEMA)

# magnetic_fields_transient_3d: the magnetic_fields_ac_3d arrays (mu_dc and sigma_dc per axis) plus the optional J_s of
# the saturating curve (allocated only when a material sets one; isotropic: refused beside differing mu_dc axes), the
# optional Jiles-Atherton set (hysteretic where ja_ms > 0; not beside J_s or a bh_curve in one element) and the optional
# remanence of linear magnets (H = nu (B - B_r); not beside J_s, a bh_curve or ja_ms in one element); the permittivity
# per axis as magnetic_fields_ac_3d's (setting displacement_current).
MAGNETIC_TRANSIENT_3D_SCHEMA = dict(MAGNETIC_AC_3D_SCHEMA)
OPTIONAL_MAGNETIC_TRANSIENT_3D_SCHEMA = {**{name: (0.0, (name,))
                                            for name in (SATURATION_ARRAY, *JA_PARAMETERS, *REMANENCE_3D_ARRAYS)},
                                         **OPTIONAL_PERMITTIVITY_3D_SCHEMA}
MAGNETIC_TRANSIENT_3D_PROPERTY_ARRAYS = {
    **{name: arrays for name, arrays in MAGNETIC_AC_3D_PROPERTY_ARRAYS.items() if name != 'mu_dc_loss'},
    SATURATION_ARRAY: (SATURATION_ARRAY,),
    **{name: (name,) for name in (*JA_PARAMETERS, *REMANENCE_3D_ARRAYS)},
}

# Nonlinear permanent magnets (magnet_law.py: knee, irreversible demagnetisation; an element follows it where
# magnet_coercivity > 0, beside its remanence) and the initial Jiles-Atherton magnetisation M0 [A/m] of the hysteretic
# elements of both transient types (the model starts at H = 0, B = mu0 M0). Optional arrays, allocated only when a
# material sets them; magnetostatics (triangles), magnetostatics_3d (tetrahedra) and both transient types read the
# magnet set.
JA_INITIAL_ARRAYS = ('ja_initial_m_x', 'ja_initial_m_y')
JA_INITIAL_3D_ARRAYS = (*JA_INITIAL_ARRAYS, 'ja_initial_m_z')
OPTIONAL_MAGNETIC_SCHEMA.update({name: (0.0, (name,)) for name in MAGNET_ARRAYS})
MAGNETIC_PROPERTY_ARRAYS.update({name: (name,) for name in MAGNET_ARRAYS})
OPTIONAL_MAGNETIC_3D_SCHEMA.update({name: (0.0, (name,)) for name in MAGNET_ARRAYS})
MAGNETIC_3D_PROPERTY_ARRAYS.update({name: (name,) for name in MAGNET_ARRAYS})
OPTIONAL_MAGNETIC_TRANSIENT_SCHEMA.update({name: (0.0, (name,)) for name in (*MAGNET_ARRAYS, *JA_INITIAL_ARRAYS)})
MAGNETIC_TRANSIENT_PROPERTY_ARRAYS.update({name: (name,) for name in (*MAGNET_ARRAYS, *JA_INITIAL_ARRAYS)})
OPTIONAL_MAGNETIC_TRANSIENT_3D_SCHEMA.update({name: (0.0, (name,)) for name in (*MAGNET_ARRAYS, *JA_INITIAL_3D_ARRAYS)})
MAGNETIC_TRANSIENT_3D_PROPERTY_ARRAYS.update({name: (name,) for name in (*MAGNET_ARRAYS, *JA_INITIAL_3D_ARRAYS)})

# Curie law (curie.py; coupling heat_magnetic_curie of coupling/definitions_curie.py): the per-item law parameters (the
# material Params of definition_curie.py) and the B-H table magnetisation scale the coupling writes (M_s(T) /
# M_s(T_ref): every bh_curve consumer multiplies the table's B - mu0 H by it, saturation.tabulated_*). Optional arrays
# without trigger properties: allocated only through the coupling's CouplingType.target_material_arrays, on every
# magnetic type.
CURIE_TEMPERATURE = 'curie_temperature'                                    # T_c [K]; 0: no Curie law in the item
CURIE_EXPONENT = 'curie_exponent'                                          # beta of M_s(T) [1]
CURIE_REFERENCE_TEMPERATURE = 'curie_reference_temperature'                # T_ref [K] of the painted values
CURIE_WEISS_CONSTANT = 'curie_weiss_constant'                              # C [K] of chi = C / (T - T_c) above T_c
REMANENCE_TEMPERATURE_COEFFICIENT = 'remanence_temperature_coefficient'    # alpha_Br [1/K]; 0: B_r follows M_s(T)
COERCIVITY_TEMPERATURE_COEFFICIENT = 'coercivity_temperature_coefficient'  # alpha_Hc [1/K]; 0: H_ci follows M_s(T)
CURIE_ARRAYS = (CURIE_TEMPERATURE, CURIE_EXPONENT, CURIE_REFERENCE_TEMPERATURE, CURIE_WEISS_CONSTANT,
                REMANENCE_TEMPERATURE_COEFFICIENT, COERCIVITY_TEMPERATURE_COEFFICIENT)
CURIE_DEFAULT_EXPONENT = 0.36            # critical exponent of the 3D Heisenberg magnet
CURIE_DEFAULT_REFERENCE_TEMPERATURE = 293.15
MAGNETIZATION_SCALE_ARRAY = 'magnetization_scale'   # 1 = the table as written (no coupling: never allocated)
OPTIONAL_CURIE_SCHEMA = {CURIE_TEMPERATURE: (0.0, ()), CURIE_EXPONENT: (CURIE_DEFAULT_EXPONENT, ()),
                         CURIE_REFERENCE_TEMPERATURE: (CURIE_DEFAULT_REFERENCE_TEMPERATURE, ()),
                         CURIE_WEISS_CONSTANT: (0.0, ()), REMANENCE_TEMPERATURE_COEFFICIENT: (0.0, ()),
                         COERCIVITY_TEMPERATURE_COEFFICIENT: (0.0, ()), MAGNETIZATION_SCALE_ARRAY: (1.0, ())}
CURIE_WRITTEN_ARRAYS = (*CURIE_ARRAYS, MAGNETIZATION_SCALE_ARRAY)   # = the coupling's target_material_arrays
for _schema in (OPTIONAL_MAGNETIC_SCHEMA, OPTIONAL_MAGNETIC_3D_SCHEMA, OPTIONAL_MAGNETIC_AC_SCHEMA,
                OPTIONAL_MAGNETIC_TRANSIENT_SCHEMA, OPTIONAL_MAGNETIC_TRANSIENT_3D_SCHEMA):
    _schema.update(OPTIONAL_CURIE_SCHEMA)
del _schema
