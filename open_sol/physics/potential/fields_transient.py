"""Vocabulary of the electric-currents time-domain type (no cupy: the definition imports it): the material arrays are
electric_currents_ac's (fields_ac: sigma_dc / eps_dc per axis, same names and defaults), the terminal drives, the
initial states, the per-element field names of 2D (x, y) and 3D (x, y, z) runs, the probe components, the terminal
series and scalar names and the renderer FieldInfos. Values are instantaneous (no phasors): J = J_cond + J_disp with
J_cond = sigma E and J_disp = eps0 eps dE/dt (the time scheme's rate); q_joule = sigma |E|^2, w_e = eps0 eps |E|^2 / 2.
With dielectric dispersion (dispersion_transient) eps is eps_inf, J_disp adds the polarisation current dP/dt, J_cond
holds the Drude carriers' current, q_joule adds the dielectric (and Drude) loss and w_e the polarisation energy."""
from ...core.renderer import FieldInfo

# voltage: held at value(t); current: a floating equipotential carrying value(t) into the domain; floating: one with
# net current 0 (its potential solved); circuit: current set by an external circuit (FieldCircuit port)
TRANSIENT_TERMINAL_DRIVES = ('voltage', 'current', 'floating', 'circuit')
# rest: phi = 0 everywhere at t0 (the drives switch on with the first step); stationary: the DC conduction solution
# -div(sigma grad phi) = q at the drives' values at t0 (sigma > 0 in every window element)
INITIAL_STATES = ('rest', 'stationary')
TRANSIENT_PROBE_COMPONENTS = ('V', 'E_abs', 'J_abs', 'J_cond_abs', 'J_disp_abs')
TRANSIENT_NODAL_FIELDS = ('V',)
# per-terminal series / scalar keys: potential [V], current into the domain [A] = conduction + displacement parts
TRANSIENT_TERMINAL_KEYS = ('voltage', 'current', 'conduction_current', 'displacement_current')
TRANSIENT_TERMINAL_UNITS = ('V', 'A', 'A', 'A')
# whole-device totals: instantaneous joule_loss (conduction, Drude carriers included) and dielectric_loss (the
# relaxation / pole losses) [W], electric_energy (field with eps_inf + polarisation) and kinetic_energy (Drude carriers)
# [J] (the last two 0 without dispersion); cumulative dissipated_energy (int (joule_loss + dielectric_loss) dt),
# input_energy (int (sum V I + source power) dt) and numerical_dissipation (input - stored change - dissipated: the time
# scheme's own loss, >= 0 for backward Euler) [J]
TRANSIENT_TOTALS = ('joule_loss', 'dielectric_loss', 'electric_energy', 'kinetic_energy', 'dissipated_energy',
                    'input_energy', 'numerical_dissipation')


def transient_field_names(dimensions) -> tuple:
    """Per-element state names of a 2D (x, y) or 3D (x, y, z) run: V (element mean), E, J_cond, J_disp and J (total)
    per axis, |E|, |J_cond|, |J_disp|, |J|, q_joule, w_e."""
    axes = 'xyz'[:int(dimensions)]
    names = ['V']
    for field in ('E', 'J_cond', 'J_disp', 'J'):
        names += [f'{field}_{axis}' for axis in axes]
        names.append(f'{field}_abs')
    return tuple(names + ['q_joule', 'w_e'])


def _infos(axes):
    infos = [FieldInfo('V', 'Electric potential', unit='V', signed=True, cmap='RdBu_r', primary=True, parity='scalar')]
    for field, label, unit in (('E', 'Electric field', 'V/m'), ('J_cond', 'Conduction current density', 'A/m^2'),
                               ('J_disp', 'Displacement current density', 'A/m^2'),
                               ('J', 'Current density (conduction + displacement)', 'A/m^2')):
        infos.append(FieldInfo(f'{field}_abs', f'{label} magnitude', unit=unit, cmap='inferno'))
        infos += [FieldInfo(f'{field}_{axis}', f'{label} {axis}', unit=unit, signed=True, cmap='RdBu_r',
                            parity=f'polar_{axis}') for axis in axes]
    infos += [FieldInfo('q_joule', 'Loss density (Joule + dielectric)', unit='W/m^3', cmap='inferno'),
              FieldInfo('w_e', 'Electric energy density (field + polarisation)', unit='J/m^3', cmap='magma')]
    infos += [FieldInfo(f'sigma_dc_{axis}{axis}', f'Static conductivity {axis}{axis}', unit='S/m', cmap='cividis')
              for axis in axes]
    infos += [FieldInfo(f'eps_dc_{axis}{axis}', f'Static relative permittivity {axis}{axis}', unit='1', cmap='YlOrBr')
              for axis in axes]
    return {info.name: info for info in infos}


CURRENTS_TRANSIENT_FIELD_INFOS = _infos('xy')       # 2D runs (triangles)
CURRENTS_TRANSIENT_3D_FIELD_INFOS = _infos('xyz')   # 3D runs (tetrahedra)
