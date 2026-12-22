"""Self-tests of magnetic_fields_transient_3d (MagneticTransientFEMPhysics3D on builtin Kuhn tetrahedra): flux
diffusion into a conducting slab after a field step against the 1D series solution (BDF2 and backward Euler), a coil
switched onto a DC source through a resistor by an external circuit (the backward-Euler RL recursion), the energy
identity and inductance of a static coil against magnetic_fields_ac_3d (cpu / gpu), the sine steady state of the slab
against magnetic_fields_ac_3d, a saturating block in a uniform applied field against the J_s curve and a bh_curve, the
Newton tangent of the curves by finite differences, and a solid conductor bar (resistance, voltage and current
drives), the slab step with periodic side faces (the tie reduction and the cell count), and open space by a BEM
exterior (the static coil of magnetic_fields_ac_3d, a saturating conducting cube without any air drawn). Specs built
fresh; registered by definition_transient3d."""
import math

import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, last_value, relative_error
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_3d import _box
from .selftests_ac_fem3d import (_COIL_CURRENT, _OPEN_FIELD, _OPEN_FREQUENCY, _OPEN_SIGMA, COARSE_COIL_CELL, _coil_spec,
                                 _open_cube_spec, _slab_spec)

TRANSIENT_3D_TYPE_NAME = 'magnetic_fields_transient_3d'   # = definition_transient3d.MAGNETIC_TRANSIENT_3D_TYPE_NAME
_MAGNETIC = 'magnetic'


def _scalar_value(name, scalar):
    """Derived value of the physics' scalar output (operation 'expression': no field reduction)."""
    return DerivedValueSpec(name, f'{_MAGNETIC}_{scalar}', [], GLOBAL_DERIVED_OPERATION)


def _derived(results, name):
    return float(results.summary()['derived'][name])


def _spec(title, size, features, cell, materials, geometry, settings, duration, backend='cpu', derived_values=()):
    """Time-dependent one-physics model on builtin Kuhn tetrahedra (Automatic 'linear': host SuperLU on cpu, cuDSS on
    gpu)."""
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1], size_z=size[2]), geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_MAGNETIC, TRANSIENT_3D_TYPE_NAME, settings=dict(settings), features=list(features))],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend=backend),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}),
        derived_values=list(derived_values))


def _series(results, feature):
    """(times, values) float64 arrays of a probe result."""
    result = results.result(_MAGNETIC, feature)
    return np.asarray(result['t'], dtype=np.float64), np.asarray(result['values'], dtype=np.float64)


# ---- magnetic_transient_3d_slab_step ----
_SLAB_CELL = 2.5e-4                    # m, Kuhn cubes (the magnetic_ac_3d_slab_skin_effect layout)
_SLAB_SIZE = (5e-4, 5e-4, 8e-3)        # m: 2 x 2 x 32 cubes
_SLAB_RANGE = (2e-3, 6e-3)             # m: the copper slab along z (thickness d = 4 mm)
_SLAB_SIGMA = 5.8e7                    # S/m
_SLAB_FIELD = 1e3                      # A/m, applied H_x stepped on at t = 0+
_SLAB_STEP, _SLAB_STEPS = 2e-6, 120    # s, steps (tau = mu0 sigma d^2 / pi^2 = 118 us: about 2 tau)
_SLAB_SKIP = 10                        # probe samples before t = 10 dt left out (the step's sharp front)
_SLAB_SERIES_TERMS = 60
# (scheme, probe tolerance, eddy-loss tolerance): BDF2 second order; backward Euler damps each mode by 1 / (1 + dt /
# tau) per step: (dt / tau)^2 / 2 x 120 steps = 1.7 % on the slowest mode's amplitude, twice that on its loss
_SLAB_RUNS = {'quadratic': ('bdf2', 1e-2, 1e-2), 'linear': ('backward_euler', 3e-2, 5e-2)}
_EDDY_LOSS_VALUE = 'P_eddy'


def _slab_tau():
    thickness = _SLAB_RANGE[1] - _SLAB_RANGE[0]
    return MU0 * _SLAB_SIGMA * thickness ** 2 / math.pi ** 2


def _slab_centre_flux(times):
    """B_x(t) at the slab centre: mu0 H0 [1 - (4 / pi) sum_n (-1)^n exp(-(2n+1)^2 t / tau) / (2n+1)]."""
    tau = _slab_tau()
    odd = 2.0 * np.arange(_SLAB_SERIES_TERMS) + 1.0
    signs = (-1.0) ** np.arange(_SLAB_SERIES_TERMS)
    series = (signs / odd)[None, :] * np.exp(-np.outer(times, odd ** 2) / tau)
    return MU0 * _SLAB_FIELD * (1.0 - 4.0 / math.pi * series.sum(axis=1))


def _slab_eddy_loss(time):
    """Eddy loss [W] over the window cross-section: area (8 H0^2 / (sigma d)) sum_{k odd} exp(-2 k^2 t / tau)."""
    thickness = _SLAB_RANGE[1] - _SLAB_RANGE[0]
    odd = 2.0 * np.arange(_SLAB_SERIES_TERMS) + 1.0
    per_area = 8.0 * _SLAB_FIELD ** 2 / (_SLAB_SIGMA * thickness) * float(np.exp(-2.0 * odd ** 2 * time
                                                                                 / _slab_tau()).sum())
    return per_area * _SLAB_SIZE[0] * _SLAB_SIZE[1]


def _slab_geometry():
    centre = (0.5 * _SLAB_SIZE[0], 0.5 * _SLAB_SIZE[1], 0.5 * sum(_SLAB_RANGE))
    return [_box('slab', (0.0, 0.0, _SLAB_RANGE[0]), (_SLAB_SIZE[0], _SLAB_SIZE[1], _SLAB_RANGE[1])),
            GeometrySpec('centre_point', 'point', dict(zip('xyz', centre)))]


def _slab_features(waveform, frequency, component):
    return [FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
            FeatureSpec('walls', 'magnetic_insulation', ['y_lo', 'y_hi']),
            FeatureSpec('applied', 'magnetic_field', ['z_lo', 'z_hi'],
                        {'H_x': _SLAB_FIELD, 'H_y': 0.0, 'H_z': 0.0, 'waveform': waveform, 'frequency': frequency,
                         'phase': 0.0}),
            FeatureSpec('centre_B', 'probe', ['centre_point'], {'component': component})]


def _slab_step_spec(order):
    scheme = _SLAB_RUNS[order][0]
    return _spec(f'3D transient eddy currents: field step on a copper slab ({order}, {scheme})', _SLAB_SIZE,
                 _slab_features('constant', 0.0, 'B_x'), _SLAB_CELL,
                 [MaterialSpec('copper', properties={'sigma_dc': _SLAB_SIGMA}, selection=['slab'])], _slab_geometry(),
                 {'time_step': _SLAB_STEP, 'time_scheme': scheme, 'discretization': order},
                 _SLAB_STEP * _SLAB_STEPS, derived_values=[_scalar_value(_EDDY_LOSS_VALUE, 'eddy_loss')])


def _check_slab_step(results_by_name):
    """The centre B_x probe series (t >= _SLAB_SKIP dt) against the series solution, max error / (mu0 H0); the final
    eddy_loss against the series loss."""
    checks = SubChecks()
    for order, results in results_by_name.items():
        _, probe_tolerance, loss_tolerance = _SLAB_RUNS[order]
        times, values = _series(results, 'centre_B')
        kept = times >= _SLAB_SKIP * _SLAB_STEP * (1.0 - 1e-9)
        error = float(np.abs(values[kept] - _slab_centre_flux(times[kept])).max()) / (MU0 * _SLAB_FIELD)
        checks.add_error(f'{order}_centre_B', error, probe_tolerance, samples=int(kept.sum()))
        checks.add_relative(f'{order}_eddy_loss', _derived(results, _EDDY_LOSS_VALUE),
                            _slab_eddy_loss(_SLAB_STEP * _SLAB_STEPS), loss_tolerance)
    return checks.result(tau=_slab_tau())


# ---- magnetic_transient_3d_periodic_slab ----
_PERIODIC_CELLS = 3   # copies along x the totals count (y: one)


def _periodic_slab_spec():
    """The slab step with periodic x and y faces in place of PMC / insulation (the 1D solution is uniform in x and
    y, so periodic in both), linear + backward Euler: the tied edge dofs and the cell count of the totals."""
    features = [FeatureSpec('cell_x', 'periodic_condition', ['x_hi'],
                            {'source_face': 'x_lo', 'periodicity': 'periodic', 'transform': 'translation',
                             'cells': _PERIODIC_CELLS}),
                FeatureSpec('cell_y', 'periodic_condition', ['y_hi'],
                            {'source_face': 'y_lo', 'periodicity': 'periodic', 'transform': 'translation',
                             'cells': 1}),
                *_slab_features('constant', 0.0, 'B_x')[2:]]
    return _spec('3D transient eddy currents: field step on a periodic copper slab (linear, backward_euler)',
                 _SLAB_SIZE, features, _SLAB_CELL,
                 [MaterialSpec('copper', properties={'sigma_dc': _SLAB_SIGMA}, selection=['slab'])], _slab_geometry(),
                 {'time_step': _SLAB_STEP, 'time_scheme': 'backward_euler', 'discretization': 'linear'},
                 _SLAB_STEP * _SLAB_STEPS, derived_values=[_scalar_value(_EDDY_LOSS_VALUE, 'eddy_loss')])


def _check_periodic_slab(results_by_name):
    """As _check_slab_step (linear tolerances), the eddy_loss x _PERIODIC_CELLS."""
    checks = SubChecks()
    results = results_by_name['periodic']
    _, probe_tolerance, loss_tolerance = _SLAB_RUNS['linear']
    times, values = _series(results, 'centre_B')
    kept = times >= _SLAB_SKIP * _SLAB_STEP * (1.0 - 1e-9)
    error = float(np.abs(values[kept] - _slab_centre_flux(times[kept])).max()) / (MU0 * _SLAB_FIELD)
    checks.add_error('centre_B', error, probe_tolerance, samples=int(kept.sum()))
    checks.add_relative('eddy_loss', _derived(results, _EDDY_LOSS_VALUE),
                        _PERIODIC_CELLS * _slab_eddy_loss(_SLAB_STEP * _SLAB_STEPS), loss_tolerance)
    return checks.result(tau=_slab_tau())


# ---- magnetic_transient_3d_rl_circuit / _coil_energy ----
_RL_SERIES, _RL_SOURCE = 1.0, 1.0      # Ohm, V
_RL_STEP, _RL_STEPS = 2e-8, 40         # s, steps
_RL_NETLIST = f'V1 in 0 DC {_RL_SOURCE:g}\nR1 in a {_RL_SERIES:g}\nX1 a 0 coil'
_RL_TOLERANCE = 1e-8                   # the circuit Schur complement and the linear field are exact
_RL_TAU_STEPS = (5.0, 200.0)           # tau / dt bounds: the recursion must see a real transient
_IDENTITY_TOLERANCE = 1e-5             # W = I lambda / 2: the gauge term at the regularisation level
_AC_TOLERANCE = 1e-4                   # L against magnetic_fields_ac_3d (another gauge scaling on one mesh)
_BACKEND_TOLERANCE = 1e-8
_ENERGY_VALUE = 'W_mag'
# gauge of the identity / exactness checks: its relative effect on the solution is of this order (the default 1e-6
# would sit at their tolerances)
_QUIET_GAUGE = 1e-9


def _transient_coil_spec(order, drive='current', backend='cpu', half=False):
    """The magnetic_ac_3d_coil_inductance coil (mu_dc 50 core, no sigma_dc; half: cut by its midplane) on coarse cells
    as a transient model: one backward-Euler step at constant current, or _RL_STEPS steps in the _RL_NETLIST circuit."""
    spec = _coil_spec(order, backend, type_name=TRANSIENT_3D_TYPE_NAME, half=half)
    physics = spec.physics[0]
    physics.settings.update({'time_step': _RL_STEP, 'time_scheme': 'backward_euler',
                             'gauge_regularization': _QUIET_GAUGE})
    physics.features[0].params.update({'drive': drive, 'waveform': 'constant'})
    steps = 1
    if drive == 'circuit':
        physics.features.append(FeatureSpec('circuit', 'external_circuit', [], {'netlist': _RL_NETLIST}))
        steps = _RL_STEPS
    spec.title = f'3D transient coil ({order}, {drive}, {backend})'
    spec.study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _RL_STEP * steps})
    spec.derived_values = [_scalar_value(_ENERGY_VALUE, 'energy')]
    return spec


def _rl_runs():
    return {'reference': _transient_coil_spec('linear'), 'circuit': _transient_coil_spec('linear', 'circuit')}


def _check_rl(results_by_name):
    """L = lambda / I and R of the current-driven run; the circuit run's R1 current per step against I_n = (V dt + L
    I_n-1) / ((R1 + R) dt + L), KVL at the last step, the coil's current, tau / dt within _RL_TAU_STEPS."""
    reference = results_by_name['reference'].result(_MAGNETIC, 'coil')
    inductance = float(reference['flux_linkage']) / _COIL_CURRENT
    resistance = _RL_SERIES + float(reference['resistance'])
    circuit = results_by_name['circuit'].result(_MAGNETIC, 'circuit')
    times, currents = [float(t) for t in circuit['times']], [float(i) for i in circuit['current_R1']]
    expected, previous, last_time = [], 0.0, 0.0
    for time in times:
        dt = time - last_time
        previous = (_RL_SOURCE * dt + inductance * previous) / (resistance * dt + inductance)
        expected.append(previous)
        last_time = time
    checks = SubChecks()
    worst = max(abs(value - target) for value, target in zip(currents, expected)) / max(abs(expected[-1]), 1e-300)
    checks.add_error('backward_euler_current', worst, _RL_TOLERANCE, measured=currents[-1], expected=expected[-1],
                     steps=len(times))
    rows = {row[0]: row for row in circuit['rows']}
    checks.add_error('kvl', abs(float(rows['R1'][2]) + float(rows['X1'][2]) - _RL_SOURCE) / _RL_SOURCE,
                     _RL_TOLERANCE)
    coil = results_by_name['circuit'].result(_MAGNETIC, 'coil')
    checks.add_error('coil_current', abs(float(coil['current']) - currents[-1]) / abs(currents[-1]), _RL_TOLERANCE)
    tau_steps = inductance / resistance / _RL_STEP
    checks.add_bound('tau_steps_min', tau_steps, _RL_TAU_STEPS[0], at_least=True)
    checks.add_bound('tau_steps_max', tau_steps, _RL_TAU_STEPS[1])
    return checks.result(inductance=inductance, resistance=resistance, tau_steps=tau_steps)


def _energy_runs():
    return {'quadratic': _transient_coil_spec('quadratic'), 'linear': _transient_coil_spec('linear'),
            'quadratic_gpu': _transient_coil_spec('quadratic', backend='gpu'), 'ac': _coil_spec('quadratic')}


def _check_energy(results_by_name):
    """W = I lambda / 2 per transient run; the quadratic L = lambda / I against magnetic_fields_ac_3d's inductance;
    the gpu flux linkage against the cpu one (when the gpu run ran)."""
    checks = SubChecks()
    linkages = {}
    for run, results in results_by_name.items():
        if run == 'ac':
            continue
        coil = results.result(_MAGNETIC, 'coil')
        linkages[run] = float(coil['flux_linkage'])
        energy = _derived(results, _ENERGY_VALUE)
        checks.add_error(f'{run}_energy_identity', abs(energy - 0.5 * _COIL_CURRENT * linkages[run]) / energy,
                         _IDENTITY_TOLERANCE)
    ac_inductance = float(results_by_name['ac'].result(_MAGNETIC, 'coil')['inductance'])
    checks.add_error('quadratic_vs_ac', relative_error(linkages['quadratic'] / _COIL_CURRENT, ac_inductance),
                     _AC_TOLERANCE)
    if 'quadratic_gpu' in linkages:
        checks.add_error('gpu_vs_cpu', relative_error(linkages['quadratic_gpu'], linkages['quadratic']),
                         _BACKEND_TOLERANCE)
    return checks.result(flux_linkages=linkages, ac_inductance=ac_inductance)


# ---- magnetic_transient_3d_bem_exterior ----
# Coil: without a conductor one step at constant current is the static field of magnetic_fields_ac_3d on the same mesh,
# the open space included.
# Cube: the eighth of magnetic_ac_3d_bem_exterior (exterior on the cube's own faces, both plane signs) conducting and
# weakly saturating in B0 sin(2 pi f t) at infinity, up to the crest, where dA/dt = 0 (the diffusion time is 1e-3 of a
# period). To first order in the susceptibility the magnetisation J is uniform and the demagnetising factor at the
# centre 1/3: mu0 H = B0 - J / 3, J = J_s a H / (1 + a H), B = B0 + 2 J / 3. A closed window would read B0 (6 % less), a
# linear cube B0 + 0.125 B0.
_OPEN_PERMEABILITY, _OPEN_POLARIZATION = 1.2, 2e-4   # mu_dc, J_s [T]: J is half its linear value at the crest
_OPEN_STEPS = 8                        # BDF2 steps up to the crest (a quarter period)
_OPEN_CENTRE_TOLERANCE = 3e-3          # of B0 + 2 J / 3 (as the linear cube of the AC case; uncalibrated)
_OPEN_BALANCE_TOLERANCE = 1e-7         # |energy_balance_error| / input_energy at Newton tolerance 1e-10 (uncalibrated)
_BALANCE_VALUE, _INPUT_VALUE = 'balance_error', 'E_in'


def _open_coil(spec, title):
    spec.title = title
    spec.physics[0].features.append(FeatureSpec('open', 'bem_exterior', []))
    return spec


def _open_saturating_cube():
    """The cube of selftests_ac_fem3d as a transient model (quadratic elements, Newton)."""
    spec = _open_cube_spec('quadratic', {'mu_dc': _OPEN_PERMEABILITY, 'saturation_polarization': _OPEN_POLARIZATION,
                                         'sigma_dc': _OPEN_SIGMA})
    spec.title = '3D transient eighth of a saturating conducting cube in open space (BEM exterior on its faces)'
    step = 0.25 / _OPEN_FREQUENCY / _OPEN_STEPS
    physics = spec.physics[0]
    physics.type = TRANSIENT_3D_TYPE_NAME
    physics.settings = {'time_step': step, 'time_scheme': 'bdf2', 'discretization': 'quadratic',
                        'nonlinear_tolerance': 1e-10, 'gauge_regularization': _QUIET_GAUGE}
    applied = next(feature for feature in physics.features if feature.type == 'external_field')
    applied.params.update({'waveform': 'sine', 'frequency': _OPEN_FREQUENCY, 'phase': 0.0})
    spec.study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': step * _OPEN_STEPS})
    spec.derived_values = [_scalar_value(_BALANCE_VALUE, 'energy_balance_error'),
                           _scalar_value(_INPUT_VALUE, 'input_energy'), _scalar_value(_ENERGY_VALUE, 'energy'),
                           _scalar_value(_ENERGY_SCALAR, 'eddy_energy')]
    return spec


def _open_runs():
    return {'ac': _open_coil(_coil_spec('linear'), '3D coil in open space (BEM exterior, AC)'),
            'coil': _open_coil(_transient_coil_spec('linear'), '3D transient coil in open space (BEM exterior)'),
            'cube': _open_saturating_cube()}


def _check_open(results_by_name):
    """coil: L = lambda / I against magnetic_fields_ac_3d and energy = I lambda / 2 (the outside energy included); cube:
    centre |B| at the crest against B0 + 2 J / 3 and the energy balance of the run."""
    checks = SubChecks()
    linkage = float(results_by_name['coil'].result(_MAGNETIC, 'coil')['flux_linkage'])
    checks.add_relative('coil_inductance', linkage / _COIL_CURRENT,
                        results_by_name['ac'].result(_MAGNETIC, 'coil')['inductance'], _AC_TOLERANCE)
    checks.add_relative('coil_energy_identity', _derived(results_by_name['coil'], _ENERGY_VALUE),
                        0.5 * _COIL_CURRENT * linkage, _IDENTITY_TOLERANCE)
    polarization, slope = 0.0, (_OPEN_PERMEABILITY - 1.0) / _OPEN_POLARIZATION   # J [T], a / mu0 [1/T]
    for _ in range(40):   # contraction by at most (mu_dc - 1) / 3
        field = _OPEN_FIELD - polarization / 3.0   # mu0 H [T]
        polarization = _OPEN_POLARIZATION * slope * field / (1.0 + slope * field)
    cube = results_by_name['cube']
    _, centre = _series(cube, 'centre_B')
    checks.add_relative('cube_centre_B', centre[-1], _OPEN_FIELD + 2.0 * polarization / 3.0, _OPEN_CENTRE_TOLERANCE,
                        steps=int(centre.size))
    supplied = _derived(cube, _INPUT_VALUE)
    checks.add_error('cube_energy_balance', abs(_derived(cube, _BALANCE_VALUE)) / abs(supplied),
                     _OPEN_BALANCE_TOLERANCE, input_energy=supplied, energy=_derived(cube, _ENERGY_VALUE),
                     eddy_energy=_derived(cube, _ENERGY_SCALAR))
    return checks.result()


# ---- magnetic_transient_3d_slab_steady_state ----
_SINE_FREQUENCY = 1e3                  # Hz (the AC slab case: skin depth 2.09 mm)
_SINE_STEP = 1e-5                      # s: 100 steps per period
_SINE_TOLERANCE = 1e-2
_ENERGY_SCALAR = 'E_eddy'


def _sine_spec():
    """Two periods with a derived_series point (eddy_energy) at each period end."""
    spec = _spec('3D transient eddy currents: copper slab in a sine field, 2 periods', _SLAB_SIZE,
                 _slab_features('sine', _SINE_FREQUENCY, 'B_abs'), _SLAB_CELL,
                 [MaterialSpec('copper', properties={'sigma_dc': _SLAB_SIGMA}, selection=['slab'])], _slab_geometry(),
                 {'time_step': _SINE_STEP, 'time_scheme': 'bdf2', 'discretization': 'quadratic'},
                 2.0 / _SINE_FREQUENCY, derived_values=[_scalar_value(_ENERGY_SCALAR, 'eddy_energy')])
    spec.study.settings['output_interval'] = 1.0 / _SINE_FREQUENCY
    return spec


def _sine_runs():
    return {'two_periods': _sine_spec(), 'ac': _slab_spec('quadratic')}


def _check_sine(results_by_name):
    """Mean eddy loss over the second period (eddy_energy(2T) - eddy_energy(T)) / T and the peak centre |B| of the
    second period against magnetic_fields_ac_3d (time average and amplitude) on the same mesh."""
    period = 1.0 / _SINE_FREQUENCY
    series = results_by_name['two_periods'].summary()['derived_series']
    periods = np.asarray(series['x'], dtype=np.float64) / period
    if periods.size != 3 or np.abs(periods - np.arange(3)).max() > 1e-6:
        raise ValueError(f'slab steady state: derived_series at {periods.tolist()} periods, expected 0, 1 and 2')
    energies = series['series'][_ENERGY_SCALAR]
    mean_loss = (float(energies[2]) - float(energies[1])) / period
    ac = results_by_name['ac']
    times, values = _series(results_by_name['two_periods'], 'centre_B')
    peak = float(values[times > period * (1.0 + 1e-9)].max())
    checks = SubChecks()
    checks.add_relative('mean_eddy_loss', mean_loss, _derived(ac, 'P_eddy'), _SINE_TOLERANCE)
    checks.add_relative('peak_centre_B', peak, last_value(ac, _MAGNETIC, 'centre_B'), _SINE_TOLERANCE)
    return checks.result()


# ---- magnetic_transient_3d_saturation ----
_SAT_PERMEABILITY, _SAT_POLARIZATION = 1000.0, 2.0   # mu_dc, J_s [T]
_SAT_FIELD, _SAT_FREQUENCY = 5e3, 50.0               # A/m amplitude, Hz
_SAT_STEP, _SAT_STEPS = 1e-3, 20                     # s: one period
_SAT_TOLERANCE = 1e-6                                # the uniform field is exact in the edge space (Newton to 1e-10)
_SAT_TABLE_H = (500.0, 1000.0, 2000.0, 3500.0, 5000.0, 8000.0)   # A/m nodes of the bh_curve twin


def _saturation_flux(field):
    """|B| [T] of the J_s curve at |H|: mu0 H + J_s a H / (1 + a H), a = mu0 (mu_dc - 1) / J_s."""
    slope = MU0 * (_SAT_PERMEABILITY - 1.0) / _SAT_POLARIZATION
    return MU0 * field + _SAT_POLARIZATION * slope * field / (1.0 + slope * field)


def _saturation_spec(curve):
    """The slab layout with a non-conducting iron layer (J_s curve, or its bh_curve table) in H_x = H0 sin(2 pi f t)
    on z_lo / z_hi: H_x = H(t) everywhere (tangential continuity), B_x = B(H(t)) in the iron."""
    if curve == 'polarization':
        properties = {'mu_dc': _SAT_PERMEABILITY, 'saturation_polarization': _SAT_POLARIZATION}
    else:
        properties = {'bh_curve': [[field, float(_saturation_flux(field))] for field in _SAT_TABLE_H]}
    features = _slab_features('sine', _SAT_FREQUENCY, 'B_x')
    features[2].params['H_x'] = _SAT_FIELD
    return _spec(f'3D transient saturation: iron layer in a uniform sine field ({curve})', _SLAB_SIZE, features,
                 _SLAB_CELL, [MaterialSpec('iron', properties=properties, selection=['slab'])], _slab_geometry(),
                 {'time_step': _SAT_STEP, 'time_scheme': 'backward_euler', 'discretization': 'linear',
                  'nonlinear_tolerance': 1e-10, 'gauge_regularization': _QUIET_GAUGE}, _SAT_STEP * _SAT_STEPS)


def _check_saturation(results_by_name):
    """Probe B_x per step against B(H0 sin(2 pi f t)) of the J_s curve and of the bh_curve's piecewise-linear B(H)
    (np.interp through the nodes), max error / max |B|."""
    nodes_h = np.concatenate(([0.0], _SAT_TABLE_H))
    nodes_b = np.concatenate(([0.0], _saturation_flux(np.asarray(_SAT_TABLE_H))))
    checks = SubChecks()
    for curve, results in results_by_name.items():
        times, values = _series(results, 'centre_B')
        field = _SAT_FIELD * np.sin(2.0 * math.pi * _SAT_FREQUENCY * times)
        magnitude = (_saturation_flux(np.abs(field)) if curve == 'polarization'
                     else np.interp(np.abs(field), nodes_h, nodes_b))
        expected = np.sign(field) * magnitude
        error = float(np.abs(values - expected).max()) / float(np.abs(expected).max())
        checks.add_error(f'{curve}_flux', error, _SAT_TOLERANCE, samples=int(times.size))
    return checks.result()


_TANGENT_SAMPLES = 40
_TANGENT_TOLERANCE = 1e-6        # central differences of h ~ 1e-6 relative (truncation h^2, round-off eps / h)


def _check_tangent(_):
    """H = dw/dB and D = dH/dB of solver_transient_fem3d.constitutive_points by central differences at random B (J_s
    curve and a bh_curve, off the table nodes)."""
    from .saturation import bh_curve
    from .solver_transient_fem3d import constitutive_points
    rng = np.random.default_rng(3)
    flux = rng.normal(size=(_TANGENT_SAMPLES, 1, 3)) * 0.8
    curves = [bh_curve([(field, float(_saturation_flux(field))) for field in _SAT_TABLE_H])]
    checks = SubChecks()
    for name, index in (('polarization', -1), ('bh_curve', 0)):
        curve_index = np.full(_TANGENT_SAMPLES, index)
        mu = np.full(_TANGENT_SAMPLES, _SAT_PERMEABILITY)
        polarization = np.full(_TANGENT_SAMPLES, _SAT_POLARIZATION)
        field, tangent, _ = constitutive_points(flux, curve_index, mu, polarization, curves)
        full = np.empty((_TANGENT_SAMPLES, 3, 3))
        for position, (row, column) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
            full[:, row, column] = full[:, column, row] = tangent[:, 0, position]
        energy_errors, tangent_errors = [], []
        for axis in range(3):
            step = np.zeros(3)
            step[axis] = 1e-6
            up = constitutive_points(flux + step, curve_index, mu, polarization, curves)
            down = constitutive_points(flux - step, curve_index, mu, polarization, curves)
            energy_errors.append(np.abs((up[2] - down[2])[:, 0] / 2e-6 - field[:, 0, axis])
                                 / np.linalg.norm(field[:, 0], axis=1))
            tangent_errors.append(np.abs((up[0] - down[0])[:, 0] / 2e-6 - full[:, :, axis]).max(axis=1)
                                  / np.abs(full).max(axis=(1, 2)))
        checks.add_error(f'{name}_field', float(np.max(energy_errors)), _TANGENT_TOLERANCE)
        checks.add_error(f'{name}_tangent', float(np.max(tangent_errors)), _TANGENT_TOLERANCE)
    return checks.result()


# ---- magnetic_transient_3d_solid_conductor ----
# m: the bar fills the window, terminals x_lo (plus) / x_hi (minus); the field does not vary along x
_BAR_SIZE = (2e-3, 1e-3, 1e-3)
_BAR_CELL = 2.5e-4
_BAR_SIGMA = 5.8e7
_BAR_VOLTAGE, _BAR_CURRENT = 1e-3, 10.0   # V, A
_BAR_STEP, _BAR_STEPS = 1e-6, 50       # s: the magnetic time mu0 sigma a^2 / (2 pi^2) ~ 4 us, 12 of them
_BAR_RESISTANCE_TOLERANCE = 1e-10      # phi0 linear in x: exact in the Lagrange space
_BAR_CURRENT_TOLERANCE = 1e-9          # the bordered row holds I to round-off
_BAR_STEADY_TOLERANCE = 1e-4           # exp(-12) of the diffusion transient


def _bar_spec(drive):
    params = {'plus_face': 'x_lo', 'minus_face': 'x_hi', 'drive': drive, 'voltage': _BAR_VOLTAGE,
              'current': _BAR_CURRENT, 'waveform': 'constant'}
    return _spec(f'3D transient solid conductor bar ({drive} drive)', _BAR_SIZE,
                 [FeatureSpec('bar', 'solid_conductor', ['bar'], params)], _BAR_CELL,
                 [MaterialSpec('copper', properties={'sigma_dc': _BAR_SIGMA}, selection=['bar'])],
                 [_box('bar', (0.0, 0.0, 0.0), _BAR_SIZE)],
                 {'time_step': _BAR_STEP, 'time_scheme': 'bdf2', 'discretization': 'quadratic'},
                 _BAR_STEP * _BAR_STEPS)


def _check_bar(results_by_name):
    """Resistance L / (sigma a b) per run; the voltage run's current after ~12 magnetic times against V / R; the
    current run's current against I."""
    resistance = _BAR_SIZE[0] / (_BAR_SIGMA * _BAR_SIZE[1] * _BAR_SIZE[2])
    checks = SubChecks()
    for drive, results in results_by_name.items():
        bar = results.result(_MAGNETIC, 'bar')
        checks.add_relative(f'{drive}_resistance', bar['resistance'], resistance, _BAR_RESISTANCE_TOLERANCE)
    voltage = results_by_name['voltage'].result(_MAGNETIC, 'bar')
    checks.add_relative('voltage_steady_current', voltage['current'], _BAR_VOLTAGE / resistance,
                        _BAR_STEADY_TOLERANCE)
    current = results_by_name['current'].result(_MAGNETIC, 'bar')
    checks.add_relative('current_held', current['current'], _BAR_CURRENT, _BAR_CURRENT_TOLERANCE)
    checks.add_relative('current_steady_voltage', current['voltage'], _BAR_CURRENT * resistance,
                        _BAR_STEADY_TOLERANCE)
    return checks.result(resistance=resistance)


TRANSIENT_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_slab_step',
        label='Magnetic fields transient 3D: flux diffusion into a slab after a field step',
        description=(f'magnetic_fields_transient_3d on Kuhn tetrahedra of {_SLAB_CELL * 1e3:g} mm: a copper slab '
                     f'(sigma_dc {_SLAB_SIGMA:g} S/m, d = {(_SLAB_RANGE[1] - _SLAB_RANGE[0]) * 1e3:g} mm along z) '
                     f'between air layers, magnetic_field H_x = {_SLAB_FIELD:g} A/m stepped on at t = 0+ on z_lo / '
                     'z_hi, PMC on the x faces, insulation on the y faces; dt '
                     f'{_SLAB_STEP:g} s x {_SLAB_STEPS} steps (tau = mu0 sigma d^2 / pi^2 = 118 us). Centre B_x '
                     'probe (t >= 10 dt) against mu0 H0 [1 - (4 / pi) sum (-1)^n exp(-(2n+1)^2 t / tau) / (2n+1)] '
                     '(max error / mu0 H0) and the final eddy_loss against area 8 H0^2 / (sigma d) sum_k odd '
                     'exp(-2 k^2 t / tau); quadratic + BDF2: 1e-2 / 1e-2, linear + backward Euler: 3e-2 / 5e-2 '
                     '(its damping error on the slowest mode).'),
        specs=lambda: {order: _slab_step_spec(order) for order in _SLAB_RUNS}, check=_check_slab_step),
    SelfTestCase(
        name='magnetic_transient_3d_periodic_slab',
        label='Magnetic fields transient 3D: slab field step with periodic side faces',
        description=('The linear backward-Euler run of magnetic_transient_3d_slab_step with periodic_condition '
                     f'features in place of the side conditions: x_lo -> x_hi ({_PERIODIC_CELLS} cells) and y_lo -> '
                     'y_hi (1 cell), edge dofs tied by the master-slave reduction. Centre B_x against the series '
                     f'solution ({_SLAB_RUNS["linear"][1]:g}) and the eddy_loss against {_PERIODIC_CELLS} x the '
                     f'series loss ({_SLAB_RUNS["linear"][2]:g}).'),
        specs=lambda: {'periodic': _periodic_slab_spec()}, check=_check_periodic_slab),
    SelfTestCase(
        name='magnetic_transient_3d_rl_circuit',
        label='Magnetic fields transient 3D: coil switched onto a DC source through a resistor',
        description=('The magnetic_ac_3d_coil_inductance coil (linear edge elements, mu_dc 50 core, no sigma_dc) on '
                     f"{COARSE_COIL_CELL * 1e6:g} um Kuhn cubes in the external_circuit "
                     f"'{_RL_NETLIST.replace(chr(10), '; ')}', backward Euler dt {_RL_STEP:g} s "
                     f'x {_RL_STEPS}: the R1 current per step against I_n = (V dt + L I_n-1) / ((R1 + R) dt + L), L '
                     'and R of the same coil current-driven on the same mesh, KVL at the last step and the coil '
                     f'current, tolerance {_RL_TOLERANCE:g}; tau / dt within {_RL_TAU_STEPS}.'),
        specs=_rl_runs, check=_check_rl),
    SelfTestCase(
        name='magnetic_transient_3d_coil_energy',
        label='Magnetic fields transient 3D: coil energy identity and inductance',
        description=('The magnetic_ac_3d_coil_inductance coil at constant current, '
                     f'{COARSE_COIL_CELL * 1e6:g} um Kuhn cubes, one backward-Euler step, no sigma_dc: energy = '
                     f'I lambda / 2 (quadratic and linear, {_IDENTITY_TOLERANCE:g}), the quadratic '
                     f'L = lambda / I against magnetic_fields_ac_3d on the same mesh ({_AC_TOLERANCE:g}), the gpu '
                     f'run against the cpu one ({_BACKEND_TOLERANCE:g}, skipped without a GPU).'),
        specs=_energy_runs, check=_check_energy, backends=('cpu', 'gpu')),
    SelfTestCase(
        name='magnetic_transient_3d_bem_exterior',
        label='Magnetic fields transient 3D: open space by a BEM exterior',
        description=('bem_exterior on every free window face. The magnetic_ac_3d_coil_inductance coil (linear edge '
                     f'elements, {COARSE_COIL_CELL * 1e6:g} um Kuhn cubes), one backward-Euler step at constant '
                     'current: L = lambda / I against magnetic_fields_ac_3d with the same exterior '
                     f'({_AC_TOLERANCE:g}), energy (with the open space) = I lambda / 2 ({_IDENTITY_TOLERANCE:g}). An '
                     f'eighth of a conducting cube (mu_dc {_OPEN_PERMEABILITY:g}, saturation_polarization '
                     f'{_OPEN_POLARIZATION:g} T, the exterior on its own faces) in a sine field applied at infinity, '
                     f'quadratic, {_OPEN_STEPS} BDF2 steps up to the crest {_OPEN_FIELD:g} T: centre B against '
                     f'B0 + 2 J / 3 (demagnetising factor 1/3, {_OPEN_CENTRE_TOLERANCE:g}), energy_balance_error below '
                     f'{_OPEN_BALANCE_TOLERANCE:g} of input_energy. Tolerances uncalibrated.'),
        specs=_open_runs, check=_check_open),
    SelfTestCase(
        name='magnetic_transient_3d_slab_steady_state',
        label='Magnetic fields transient 3D: sine steady state of a slab against the AC solver',
        description=(f'The slab of magnetic_transient_3d_slab_step in H_x = {_SLAB_FIELD:g} sin(2 pi {_SINE_FREQUENCY:g} '
                     f't) A/m, quadratic, BDF2 dt {_SINE_STEP:g} s, two periods: the mean eddy loss over the second '
                     'one (difference of eddy_energy at the period ends / T) against the time-averaged eddy_loss of '
                     'magnetic_fields_ac_3d and the peak centre |B| of the second period against its amplitude, on '
                     f'the same mesh, tolerance {_SINE_TOLERANCE:g} (the start-up transient decays as exp(-t / 118 '
                     'us)).'),
        specs=_sine_runs, check=_check_sine),
    SelfTestCase(
        name='magnetic_transient_3d_saturation',
        label='Magnetic fields transient 3D: saturating layer in a uniform field',
        description=(f'A non-conducting iron layer (mu_dc {_SAT_PERMEABILITY:g}, saturation_polarization '
                     f'{_SAT_POLARIZATION:g} T; twin: a bh_curve through the curve at {len(_SAT_TABLE_H)} nodes) in '
                     f'H_x = {_SAT_FIELD:g} sin(2 pi {_SAT_FREQUENCY:g} t) A/m on z_lo / z_hi (PMC x faces, '
                     'insulation y faces): H_x is uniform, so the probe B_x per step equals B(H(t)) of the curve '
                     '(mu0 H + J_s a H / (1 + a H), a = mu0 (mu_dc - 1) / J_s; the table: piecewise linear) exactly '
                     f'in the edge space; Newton tolerance 1e-10, max error / max |B| {_SAT_TOLERANCE:g}.'),
        specs=lambda: {curve: _saturation_spec(curve) for curve in ('polarization', 'bh_curve')},
        check=_check_saturation),
    SelfTestCase(
        name='magnetic_transient_3d_newton_tangent',
        label='Magnetic fields transient 3D: Newton tangent of the B-H curves',
        description=('CPU, no run: solver_transient_fem3d.constitutive_points at random B (J_s curve and a bh_curve): '
                     'H against central differences of the energy density w(B) and the tangent nu I + (nu_d - nu) e '
                     f'e^T against central differences of H, tolerance {_TANGENT_TOLERANCE:g}.'),
        specs=lambda: {}, check=_check_tangent),
    SelfTestCase(
        name='magnetic_transient_3d_solid_conductor',
        label='Magnetic fields transient 3D: solid conductor bar with terminals',
        description=(f'A copper bar filling a {_BAR_SIZE[0] * 1e3:g} x {_BAR_SIZE[1] * 1e3:g} x '
                     f'{_BAR_SIZE[2] * 1e3:g} mm window, terminals x_lo (plus) and x_hi (minus), insulation '
                     'everywhere, quadratic, BDF2: the DC resistance 1 / int sigma |grad phi0|^2 against L / (sigma a '
                     f'b) ({_BAR_RESISTANCE_TOLERANCE:g}); voltage drive {_BAR_VOLTAGE:g} V: the current after '
                     f'{_BAR_STEPS} steps of {_BAR_STEP:g} s against V / R; current drive {_BAR_CURRENT:g} A: the '
                     f'current held ({_BAR_CURRENT_TOLERANCE:g}) and the voltage against I R '
                     f'({_BAR_STEADY_TOLERANCE:g}).'),
        specs=lambda: {drive: _bar_spec(drive) for drive in ('voltage', 'current')}, check=_check_bar),
)
