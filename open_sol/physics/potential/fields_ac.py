"""Vocabulary of electric_currents_ac (no cupy: the definition imports it): the material arrays (the electric_currents
sigma_dc and electrostatics eps_dc arrays per axis, same names and defaults, so a sigma_dc(heat_T) update reaches every
physics reading them), the per-element field names of 2D (x, y) and 3D (x, y, z) runs, the probe components and the
renderer FieldInfos, the dielectric dispersion arrays / properties of the AC type. Phasors are exp(+j omega t) peak
amplitudes; q_joule and w_e are time averages."""
from ...core.renderer import FieldInfo

CONDUCTIVITY_ARRAYS = ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz')
PERMITTIVITY_ARRAYS = ('eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz')
CURRENTS_AC_SCHEMA = {**{name: 0.0 for name in CONDUCTIVITY_ARRAYS}, **{name: 1.0 for name in PERMITTIVITY_ARRAYS}}
CURRENTS_AC_PROPERTY_ARRAYS = {
    'sigma_dc': CONDUCTIVITY_ARRAYS,
    'sigma_dc_xx': ('sigma_dc_xx',), 'sigma_dc_yy': ('sigma_dc_yy',), 'sigma_dc_zz': ('sigma_dc_zz',),
    'eps_dc': PERMITTIVITY_ARRAYS,
    'eps_dc_xx': ('eps_dc_xx',), 'eps_dc_yy': ('eps_dc_yy',), 'eps_dc_zz': ('eps_dc_zz',),
}
OPERATOR_ARRAYS = frozenset(CURRENTS_AC_SCHEMA)
# Dielectric dispersion (electric_currents_ac and _transient; core.dielectric_dispersion): optional per-element arrays,
# each a material property of the same name, allocated when a material sets one (the four relaxation arrays
# together), and the per-region pole tables (no array: the create reads the material regions).
RELAXATION_ARRAYS = ('relaxation_delta_eps', 'relaxation_tau', 'relaxation_alpha', 'relaxation_beta')
DISPERSION_ARRAYS = ('eps_dc_loss', *RELAXATION_ARRAYS, 'drude_tau')
_DISPERSION_DEFAULTS = {'eps_dc_loss': 0.0, 'relaxation_delta_eps': 0.0, 'relaxation_tau': 0.0,
                        'relaxation_alpha': 0.0, 'relaxation_beta': 1.0, 'drude_tau': 0.0}
OPTIONAL_DISPERSION_SCHEMA = {name: (_DISPERSION_DEFAULTS[name], RELAXATION_ARRAYS if name in RELAXATION_ARRAYS
                                     else (name,)) for name in DISPERSION_ARRAYS}
POLE_TABLE_PROPERTIES = ('debye_poles', 'lorentz_poles')
DISPERSION_PROPERTY_NAMES = (*DISPERSION_ARRAYS, *POLE_TABLE_PROPERTIES)
# the time domain takes no active medium (definition_ac validation, dispersion_transient.transient_poles)
ACTIVE_POLE_TEXT = (
    'a negative dispersion strength or Lorentz damping gives energy to the field, so a transient can grow without '
    'bound: electric_currents_transient refuses it (no override); electric_currents_ac can run it')
# of a run overriding the check eps_inf = eps_dc - sum delta_eps > 0 (core.model_check; electric_currents_ac only)
NEGATIVE_EPS_INF_CONSEQUENCE = (
    'the phasor solve takes the formula as it stands; well above the relaxation frequencies Re eps is negative there, '
    'which no passive insulator has: potentials, currents and forces at those frequencies are unreliable and '
    'electric_energy is no stored energy')
AC_OPERATOR_ARRAYS = OPERATOR_ARRAYS | frozenset(DISPERSION_ARRAYS)   # the AC / transient operators read these too
# voltage: held at its phasor; current: a floating equipotential carrying a given current; floating: one with net
# current 0 (unknown potential, reported); circuit: current set by an external circuit
TERMINAL_DRIVES = ('voltage', 'current', 'floating', 'circuit')
# Per-terminal results (table columns after 'feature', scalars <terminal>_<key>).
TERMINAL_RESULT_KEYS = ('voltage_re', 'voltage_im', 'current_re', 'current_im', 'impedance_re', 'impedance_im',
                        'power')
TERMINAL_RESULT_UNITS = ('V', 'V', 'A', 'A', 'Ohm', 'Ohm', 'W')
# Per prescribed current (current_density, current_source): the mean potential over its boundary / volume, the injected
# current, S = V I* / 2 (real, imaginary part; > 0 / inductive fed into the domain)
SOURCE_RESULT_KEYS = ('voltage_re', 'voltage_im', 'current_re', 'current_im', 'power', 'reactive_power')
SOURCE_RESULT_UNITS = ('V', 'V', 'A', 'A', 'W', 'var')
EXTERIOR_CURRENT_KEYS = ('exterior_current_re', 'exterior_current_im')   # infinite elements: the current to infinity
PROBE_COMPONENTS = ('V_abs', 'V_phase', 'E_abs', 'J_abs')
NODAL_FIELDS = ('V_re', 'V_im', 'V_abs')


def element_field_names(dimensions) -> tuple:
    """Per-element state names of a 2D (x, y) or 3D (x, y, z) run: V at the centroid (re, im, abs), the element means
    of E and of the total current density J = (sigma + j omega eps0 eps) E (re, im per axis, abs), q_joule, w_e."""
    axes = 'xyz'[:int(dimensions)]
    names = list(NODAL_FIELDS)
    for field in ('E', 'J'):
        names += [f'{field}_{axis}_{part}' for axis in axes for part in ('re', 'im')]
        names.append(f'{field}_abs')
    return tuple(names + ['q_joule', 'w_e'])


def _phasor_infos(name, label, unit, parity):
    return (FieldInfo(f'{name}_re', f'{label}, real part', unit=unit, signed=True, cmap='RdBu_r', parity=parity),
            FieldInfo(f'{name}_im', f'{label}, imaginary part', unit=unit, signed=True, cmap='RdBu_r', parity=parity))


def _infos(axes):
    infos = [FieldInfo('V_abs', 'Electric potential amplitude', unit='V', cmap='viridis', primary=True),
             *_phasor_infos('V', 'Electric potential', 'V', 'scalar'),
             FieldInfo('E_abs', 'Electric field amplitude', unit='V/m', cmap='viridis')]
    infos += [info for axis in axes for info in _phasor_infos(f'E_{axis}', f'Electric field {axis}', 'V/m',
                                                              f'polar_{axis}')]
    infos.append(FieldInfo('J_abs', 'Current density amplitude (conduction + displacement)', unit='A/m^2',
                           cmap='inferno'))
    infos += [info for axis in axes for info in _phasor_infos(f'J_{axis}', f'Current density {axis} (conduction + '
                                                                           'displacement)', 'A/m^2', f'polar_{axis}')]
    infos += [FieldInfo('q_joule', 'Loss density, conduction + dielectric (time average)', unit='W/m^3',
                        cmap='inferno'),
              FieldInfo('w_e', 'Electric energy density (time average)', unit='J/m^3', cmap='magma')]
    infos += [FieldInfo(f'sigma_dc_{axis}{axis}', f'Static conductivity {axis}{axis}', unit='S/m', cmap='cividis')
              for axis in axes]
    infos += [FieldInfo(f'eps_dc_{axis}{axis}', f'Static relative permittivity {axis}{axis}', unit='1', cmap='YlOrBr')
              for axis in axes]
    return {info.name: info for info in infos}


CURRENTS_AC_FIELD_INFOS = _infos('xy')       # 2D runs (triangles)
CURRENTS_AC_3D_FIELD_INFOS = _infos('xyz')   # 3D runs (tetrahedra)
