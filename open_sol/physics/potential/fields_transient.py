"""Vocabulary of the electric-currents time-domain type (no cupy: the definition imports it): the material arrays are
electric_currents_ac's (fields_ac: sigma_dc / eps_dc per axis, same names and defaults), the terminal drives, the
initial states, the per-element field names of 2D (x, y) and 3D (x, y, z) runs, the probe components, the terminal
series and scalar names and the renderer FieldInfos. Values are instantaneous (no phasors): J = J_cond + J_disp with
J_cond = sigma E and J_disp = d(eps0 eps E)/dt (the time scheme's rate); q_joule = sigma |E|^2, w_e = eps0 eps
|E|^2 / 2.
sigma is the strained tensor with a piezoresistive coupling; with heat_currents_seebeck J_cond = sigma (E - S grad T) and
q_joule = J_cond . E (element means).
With dielectric dispersion (dispersion_transient) eps is eps_inf, J_disp adds the polarisation current dP/dt, J_cond
holds the Drude carriers' current, q_joule adds the dielectric (and Drude) loss and w_e the polarisation energy.
With ferroelectric hysteresis (ferroelectric.py) D = eps0 eps_dc E + P(E, history) on the hysteretic elements: P is a
state field (0 elsewhere), J_disp adds dP/dt, w_e stays the field part eps0 eps_dc |E|^2 / 2 and the polarisation work
int E . dP is the total hysteresis_energy (not in q_joule)."""
import numpy as np

from ...core.renderer import FieldInfo

# voltage: held at value(t); current: a floating equipotential carrying value(t) into the domain; floating: one with
# net current 0 (its potential solved); circuit: current set by an external circuit (FieldCircuit port)
TRANSIENT_TERMINAL_DRIVES = ('voltage', 'current', 'floating', 'circuit')
# rest: phi = 0 everywhere at t0 (the drives switch on with the first step); stationary: the DC conduction solution
# -div(sigma grad phi) = q at the drives' values at t0 (sigma > 0 in every window element)
INITIAL_STATES = ('rest', 'stationary')
# E_z / P_z only in 3D runs (add_probe_at refuses them in 2D); P: the ferroelectric polarisation (0 off its elements)
TRANSIENT_PROBE_COMPONENTS = ('V', 'E_abs', 'J_abs', 'J_cond_abs', 'J_disp_abs', 'E_x', 'E_y', 'E_z', 'P_abs', 'P_x',
                              'P_y', 'P_z')
TRANSIENT_NODAL_FIELDS = ('V',)
# per-terminal series / scalar keys: potential [V], current into the domain [A] = conduction + displacement parts
TRANSIENT_TERMINAL_KEYS = ('voltage', 'current', 'conduction_current', 'displacement_current')
TRANSIENT_TERMINAL_UNITS = ('V', 'A', 'A', 'A')
# per boundary current density: the area mean of the potential, the injected current, the power int V J_n dS (> 0 in)
TRANSIENT_SOURCE_KEYS = ('voltage', 'current', 'power')
TRANSIENT_SOURCE_UNITS = ('V', 'A', 'W')
# per surface compensation: the current the surroundings bring into the domain, its time integral
TRANSIENT_LEAK_KEYS = ('current', 'charge')
TRANSIENT_LEAK_UNITS = ('A', 'C')
# with charge traps (charge_traps.py): the trapped charge of the whole device [C], the largest share of the filled or
# empty traps it uses up (1: the trap-limited field)
TRAP_SCALARS = ('trapped_charge', 'trap_used_share')
TRAP_SCALAR_UNITS = ('C', '1')
EXTERIOR_CURRENT_SCALAR = 'exterior_current'   # infinite elements: the current to infinity [A] (> 0 out)
# ferroelectric hysteresis (electric Jiles-Atherton, ferroelectric.py): material arrays Ps [C/m^2], a [V/m], k [V/m],
# c [1], alpha [m/F], optional (allocated together when a material sets one; ferro_ps > 0 marks a hysteretic element)
FERRO_PARAMETERS = ('ferro_ps', 'ferro_a', 'ferro_k', 'ferro_c', 'ferro_alpha')
OPTIONAL_FERRO_SCHEMA = {name: (0.0, FERRO_PARAMETERS) for name in FERRO_PARAMETERS}
# bound of the feedback alpha Ps (2 (1 - c) / k + c / (3 a)) >= alpha dP/dEe: keeps 1 - alpha dP/dEe >= 0.1; for the
# vector model the same bound holds on the largest eigenvalue of the tensor dP/dEe (ferro_parameter_problems). From here
# up to 1 (dP/dE still finite and >= 0) the model runs only with model_check 'warning' (ferro_feedback_refusal)
MAX_FERRO_FEEDBACK = 0.9
# setting ferroelectric_model: 'component' (a scalar Jiles-Atherton per axis, ferroelectric.ElectricJilesAtherton) or
# 'vector' (isotropic, ferroelectric_vector.VectorElectricJilesAtherton); the first is the default
FERRO_MODELS = ('component', 'vector')
# whole-device totals: instantaneous joule_loss (conduction, Drude carriers included) and dielectric_loss (the
# relaxation / pole losses) [W], electric_energy (field with eps_inf + polarisation) and kinetic_energy (Drude carriers)
# [J] (the last two 0 without dispersion); cumulative dissipated_energy (int (joule_loss + dielectric_loss) dt),
# input_energy (int (sum V I + source power) dt) and numerical_dissipation (input - stored change - dissipated: the time
# scheme's own loss, >= 0 for backward Euler) [J]; hysteresis_energy: the cumulative ferroelectric polarisation work
# int int E . dP dV (trapezoid per step; after closed cycles the hysteresis loss, 0 without ferroelectrics) [J], taken
# out of numerical_dissipation
TRANSIENT_TOTALS = ('joule_loss', 'dielectric_loss', 'electric_energy', 'kinetic_energy', 'dissipated_energy',
                    'input_energy', 'numerical_dissipation', 'hysteresis_energy')


def ferro_parameter_problems(ps, a, k, c, alpha) -> list:
    """The violated rules (texts) of ferroelectric Jiles-Atherton parameters (floats or arrays, all values checked):
    finite values, ferro_ps, ferro_a, ferro_k > 0, 0 <= ferro_c < 1, ferro_alpha >= 0, ferro_alpha ferro_ps / 3 <
    ferro_a (the anhysteretic curve does not fold back) and the feedback alpha Ps (2 (1 - c) / k + c / (3 a)) < 1
    (dP / dE stays finite and >= 0; ferro_feedback_refusal judges the range below). Shared by the solver's models and
    the validation. The same rules serve the vector model (FERRO_MODELS): the anhysteretic Jacobian Ps / a [L'(x) e e^T
    + L(x) / x (I - e e^T)] has eigenvalues <= Ps / (3 a) (L' and L(x) / x <= 1 / 3), and the irreversible tensor (Pan -
    Pirr)(Pan - Pirr)^T / (k |Pan - Pirr|) the one eigenvalue |Pan - Pirr| / k <= 2 Ps / k (Pirr moves toward Pan in
    steps closing < 1 of the gap, so |Pirr| <= Ps as |Pan| <= Ps), so alpha times the largest eigenvalue of dP / dEe
    obeys the scalar bound."""
    ps, a, k, c, alpha = (np.asarray(value, dtype=np.float64) for value in (ps, a, k, c, alpha))
    if not np.all(np.isfinite(ps + a + k + c + alpha)):
        return ['finite ferro_ps, ferro_a, ferro_k, ferro_c and ferro_alpha']
    problems = [rule for valid, rule in ((ps > 0.0, 'ferro_ps > 0'), (a > 0.0, 'ferro_a > 0'),
                                         (k > 0.0, 'ferro_k > 0'), ((c >= 0.0) & (c < 1.0), '0 <= ferro_c < 1'),
                                         (alpha >= 0.0, 'ferro_alpha >= 0')) if not np.all(valid)]
    if problems:
        return problems
    if np.any(alpha * ps / 3.0 >= a):
        problems.append('ferro_alpha ferro_ps / 3 < ferro_a (else the anhysteretic curve folds back)')
    feedback = ferro_feedback(ps, a, k, c, alpha)
    if np.any(feedback >= 1.0):
        problems.append(f'{_FEEDBACK_TEXT} < {MAX_FERRO_FEEDBACK:g} (got {float(np.max(feedback)):.3g}: from 1 on the '
                        'mean-field feedback can make the polarisation jump and dP / dE change sign)')
    return problems


_FEEDBACK_TEXT = 'ferro_alpha ferro_ps (2 (1 - ferro_c) / ferro_k + ferro_c / (3 ferro_a))'


def ferro_feedback(ps, a, k, c, alpha):
    """The largest mean-field feedback alpha dP / dEe of ferroelectric Jiles-Atherton parameters (floats or arrays)."""
    return alpha * ps * (2.0 * (1.0 - c) / k + c / (3.0 * a))


def ferro_feedback_refusal(ps, a, k, c, alpha) -> tuple | None:
    """(message, consequence) of the overridable refusal (core.model_check) of valid parameters
    (ferro_parameter_problems) whose feedback reaches MAX_FERRO_FEEDBACK, or None."""
    largest = float(np.max(ferro_feedback(ps, a, k, c, alpha), initial=0.0))
    if largest < MAX_FERRO_FEEDBACK:
        return None
    return (f'ferroelectric hysteresis needs {_FEEDBACK_TEXT} < {MAX_FERRO_FEEDBACK:g} (got {largest:.3g}: the '
            'mean-field feedback makes the polarisation nearly jump)',
            'the polarisation rises almost as a jump at the coercive field (dP / dE up to '
            f'{1.0 / (1.0 - largest):.3g} x its slope without the coupling), so the loop there depends strongly on '
            'ferro_alpha and the time step, and the Newton steps may fail to converge')


def transient_field_names(dimensions) -> tuple:
    """Per-element state names of a 2D (x, y) or 3D (x, y, z) run: V (element mean), E, J_cond, J_disp, J (total) and
    P (ferroelectric polarisation, 0 without) per axis, |E|, |J_cond|, |J_disp|, |J|, |P|, q_joule, w_e."""
    axes = 'xyz'[:int(dimensions)]
    names = ['V']
    for field in ('E', 'J_cond', 'J_disp', 'J', 'P'):
        names += [f'{field}_{axis}' for axis in axes]
        names.append(f'{field}_abs')
    return tuple(names + ['q_joule', 'w_e'])


def _infos(axes):
    infos = [FieldInfo('V', 'Electric potential', unit='V', signed=True, cmap='RdBu_r', primary=True, parity='scalar')]
    for field, label, unit in (('E', 'Electric field', 'V/m'), ('J_cond', 'Conduction current density', 'A/m^2'),
                               ('J_disp', 'Displacement current density', 'A/m^2'),
                               ('J', 'Current density (conduction + displacement)', 'A/m^2'),
                               ('P', 'Ferroelectric polarisation', 'C/m^2')):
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

# Charge traps (charge_traps.py), computed when read: output fields, no state() entries
TRAP_FIELD_INFOS = {
    'trap_charge': FieldInfo('trap_charge', 'Charge held in traps', unit='C/m^3', signed=True, cmap='RdBu_r',
                             parity='scalar'),
    'trap_filling': FieldInfo('trap_filling', 'Share of the traps that hold an electron', unit='1', cmap='viridis'),
    'trap_conductivity': FieldInfo('trap_conductivity', 'Conductivity of the carriers released by traps', unit='S/m',
                                   cmap='cividis')}
