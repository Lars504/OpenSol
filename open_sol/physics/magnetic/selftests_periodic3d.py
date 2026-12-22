"""Self-tests of the periodic_steady_state study of magnetic_fields_transient_3d (harmonic balance, periodic_fem3d.py):
a linear conducting core in a resistive coil, driven by a current and by a voltage, against the impedance and the loss
of magnetic_fields_ac_3d on the same mesh; a saturating layer in a uniform sine field, whose H and B(H) are known at
every time, and the same layer conducting (energy balance); a solid conductor with terminals on mirror planes, both
drives with a dc part, against magnetic_fields_ac_3d and its dc resistance; a scripted antiperiodic sector (saturating,
quadratic elements, a current-driven bar) against its full box. Specs built fresh; registered by
definition_transient3d."""
import cmath
import math

import numpy as np

from ...model.schema import PERIODIC_STEADY_STATE_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, last_value
from ...model.spec import DerivedValueSpec, FeatureSpec, GeometrySpec, MaterialSpec, StudySpec
from .selftests_ac_fem3d import (_POWER_VALUE, BUS_CURRENT, BUS_FREQUENCY, BUS_SIGMA, BUS_SIZE, BUS_VOLTAGE,
                                 COARSE_COIL_CELL, MAGNETIC_AC_3D_TYPE_NAME, _coil_spec, bus_spec, complex_result,
                                 result_impedance)
from .selftests_periodic import _phasors
from .selftests_transient3d import (_QUIET_GAUGE, _SAT_FIELD, _SAT_FREQUENCY, _SAT_PERMEABILITY, _SAT_POLARIZATION,
                                    TRANSIENT_3D_TYPE_NAME, _derived, _saturation_flux, _saturation_spec, _scalar_value)

_MAGNETIC = 'magnetic'
_NEWTON = 1e-10
_LOSS_VALUE, _ENERGY_VALUE, _INPUT_VALUE, _EDDY_VALUE = 'P_eddy', 'W_mean', 'W_input', 'W_eddy'


def _study(highest_order):
    return StudySpec(type=PERIODIC_STEADY_STATE_STUDY, settings={
        'period': 0.0, 'highest_order': highest_order, 'harmonics': 'auto', 'n_samples': 2, 'newton_tolerance': _NEWTON,
        'newton_max_iterations': 60})


# ---- magnetic_periodic_3d_linear_ac ----
_FREQUENCY = 1e5               # Hz: skin depth 30 um in the 80 um thick core
_SIGMA = 5.8e7                 # S/m, core and winding
_CURRENT, _VOLTAGE = 0.2, 1.0  # A, V
_OFFSET = 0.5                  # of the voltage drive, x its amplitude: a dc current V0 / R (orders 0 and 1)
# one system per order, both by a host factor; the gauge terms differ (by 1 / mu_e) at _QUIET_GAUGE x O(mu_r)
_AC_TOLERANCE = 1e-5
_DC_TOLERANCE = 1e-9           # I_0 = offset V / R: the coil row alone


def _linear_spec(drive):
    """The magnetic_ac_3d_coil_inductance coil (linear elements, coarse cubes) with a conducting core and a resistive
    winding: magnetic_fields_ac_3d ('ac') or the periodic study with the coil driven by a sine 'current' / an offset
    sine 'voltage'."""
    ac = drive == 'ac'
    spec = _coil_spec('linear', type_name=MAGNETIC_AC_3D_TYPE_NAME if ac else TRANSIENT_3D_TYPE_NAME)
    spec.title = f'3D periodic steady state: coil with a conducting core ({drive})'
    physics = spec.physics[0]
    physics.settings['gauge_regularization'] = _QUIET_GAUGE
    spec.materials[0].properties['sigma_dc'] = _SIGMA
    spec.materials.append(MaterialSpec('copper', properties={'sigma_dc': _SIGMA}, selection=['winding']))
    if ac:
        physics.settings['frequency'] = _FREQUENCY
    else:
        physics.features[0].params.update({
            'drive': drive, 'current': _CURRENT, 'voltage': _VOLTAGE, 'waveform': 'sine', 'frequency': _FREQUENCY,
            'offset': _OFFSET if drive == 'voltage' else 0.0})
        physics.features.append(FeatureSpec('harmonics', 'harmonic_analysis', [],
                                            {'period': 0.0, 'n_harmonics': 1, 'field': 'B_x'}))
        spec.study = _study(1)
    spec.derived_values = [_scalar_value(_LOSS_VALUE, 'eddy_loss')]
    return spec


def _check_linear(results_by_name):
    """V_1 / I_1 of both drives against the AC impedance, the eddy loss per |I_1|^2 against the AC one, the drives held,
    the dc current V_0 / R."""
    checks = SubChecks()
    reference = results_by_name['ac'].result(_MAGNETIC, 'coil')
    impedance = result_impedance(reference)
    loss = _derived(results_by_name['ac'], _LOSS_VALUE) / abs(complex_result(reference, 'current')) ** 2
    for drive, amplitude in (('current', _CURRENT), ('voltage', _VOLTAGE)):
        results = results_by_name[drive]
        phasors = {name: _phasors(results, f'coil_{name}') for name in ('current', 'voltage')}
        measured = phasors['voltage'][1] / phasors['current'][1]
        checks.add_error(f'{drive}_impedance', abs(measured - impedance) / abs(impedance), _AC_TOLERANCE,
                         measured=[measured.real, measured.imag], expected=[impedance.real, impedance.imag])
        checks.add_error(f'{drive}_drive', abs(phasors[drive][1] + 1j * amplitude) / amplitude, _AC_TOLERANCE)
        checks.add_relative(f'{drive}_eddy_loss', _derived(results, _LOSS_VALUE) / abs(phasors['current'][1]) ** 2,
                            loss, _AC_TOLERANCE)
    resistance = float(results_by_name['voltage'].result(_MAGNETIC, 'coil')['resistance'])
    checks.add_relative('voltage_dc_current', _phasors(results_by_name['voltage'], 'coil_current')[0],
                        _OFFSET * _VOLTAGE / resistance, _DC_TOLERANCE)
    return checks.result(resistance=resistance)


# ---- magnetic_periodic_3d_saturating ----
_HIGHEST = 15
_LAW_TOLERANCE = 1e-9          # (H, B) of one element on the closed curve: its closed-form inverse
_FIELD_TOLERANCE = 1e-6        # the uniform field is exact in the edge space (Newton to 1e-10 of all force terms)
_IRON_SIGMA = 2e6              # S/m of the conducting twin (skin depth 1.6 mm unsaturated, layer 4 mm)
_BALANCE_TOLERANCE = 1e-2      # its |input - eddy| / eddy energy: aliasing of the stored energy's rate


def _saturating_spec(conducting):
    """magnetic_transient_3d_saturation's iron layer (J_s curve) under the periodic study, with a B-H loop."""
    spec = _saturation_spec('polarization')
    spec.title = f"3D periodic steady state: {'conducting ' if conducting else ''}iron layer in a uniform sine field"
    if conducting:
        spec.materials[0].properties['sigma_dc'] = _IRON_SIGMA
    spec.physics[0].features += [
        FeatureSpec('loop', 'bh_loop', ['centre_point'], {'axis': 'x'}),
        FeatureSpec('harmonics', 'harmonic_analysis', [], {'period': 0.0, 'n_harmonics': _HIGHEST, 'field': 'H_x'})]
    spec.study = _study(_HIGHEST)
    spec.derived_values = [_scalar_value(_ENERGY_VALUE, 'energy'), _scalar_value(_INPUT_VALUE, 'input_energy'),
                           _scalar_value(_EDDY_VALUE, 'eddy_energy')]
    return spec


def _check_saturating(results_by_name):
    """Insulating iron: every sample of the period on B(H); the harmonics of H up to the highest order those of H0 sin
    (H_x is continuous: the applied field everywhere); the probe's harmonics those of the B samples; no work over the
    period. Conducting iron: the energy balance."""
    checks = SubChecks()
    results = results_by_name['insulating']
    loop = results.result(_MAGNETIC, 'loop')
    field, flux = (np.asarray(values, dtype=np.float64)[:-1] for values in (loop['x'], loop['series']['B_x']))
    expected = np.sign(field) * _saturation_flux(np.abs(field))
    peak = float(np.abs(flux).max())
    checks.add_error('law', float(np.abs(flux - expected).max()) / peak, _LAW_TOLERANCE, samples=int(field.size))
    field_harmonics, flux_harmonics = (2.0 * np.fft.rfft(values)[:_HIGHEST + 1] / field.size
                                       for values in (field, flux))
    drive = np.zeros(_HIGHEST + 1, dtype=np.complex128)
    drive[1] = -1j * _SAT_FIELD
    checks.add_error('uniform_field', float(np.abs(field_harmonics - drive).max()) / _SAT_FIELD, _FIELD_TOLERANCE)
    probe = np.asarray(_phasors(results, 'centre_B')[1:])
    checks.add_error('probe_harmonics', float(np.abs(probe - flux_harmonics[1:]).max()) / peak, _FIELD_TOLERANCE)
    checks.add_bound('third_harmonic', abs(probe[2]) / abs(probe[0]), 1e-2, at_least=True)   # it saturates
    checks.add_error('no_work', abs(_derived(results, _INPUT_VALUE)) / _derived(results, _ENERGY_VALUE),
                     _FIELD_TOLERANCE)
    conducting = results_by_name['conducting']
    eddy = _derived(conducting, _EDDY_VALUE)
    checks.add_error('conducting_balance', abs(_derived(conducting, _INPUT_VALUE) - eddy) / eddy, _BALANCE_TOLERANCE)
    return checks.result(peak=peak)


# ---- magnetic_periodic_3d_solid_conductor ----
# the quarter busbar: half width (symmetry y_lo: current_factor 2) and half length (terminal x_hi on an antisymmetry
# plane: voltage_factor 2), 2 x 1 x 16 cubes; the z sides are insulation, the return path of the current
_BUS_QUARTER = (0.5 * BUS_SIZE[0], 0.5 * BUS_SIZE[1], BUS_SIZE[2])
_BUS_FACES = {'symmetry': ['y_lo'], 'perfect_magnetic_conductor': ['y_hi'], 'antisymmetry': ['x_hi']}
_BUS_PHASE = 30.0              # deg: the shown sample t = T holds a part of the sine
_BUS_OFFSET = 3.0              # x the amplitude: orders 0 and 1, J never reverses (|J| has no further orders)
_BUS_POINT = tuple(share * length for share, length in zip((0.3, 0.4, 0.45), _BUS_QUARTER))   # inside an element
_BUS_AC_TOLERANCE = 1e-6       # the same system per order as magnetic_fields_ac_3d, two host factors
_BUS_EXACT_TOLERANCE = 1e-9    # terminal rows and the energy identity: round-off of the bordered factor
_BUS_FIELD_TOLERANCE = 1e-5    # float32 element fields and probe samples
_SAMPLE_VALUE, _MEAN_VALUE = 'J_sample', 'J_mean'


def _conductor_spec(drive):
    """The quarter busbar: magnetic_fields_ac_3d ('ac', voltage drive) or the periodic study with an offset sine
    'voltage' / 'current' drive, the harmonic analysis of J_x and a |J| probe."""
    ac = drive == 'ac'
    spec = bus_spec('voltage' if ac else drive, size=_BUS_QUARTER, faces=_BUS_FACES,
                    title=f'3D periodic steady state: solid conductor busbar ({drive})')
    if ac:
        return spec
    physics = spec.physics[0]
    physics.type = TRANSIENT_3D_TYPE_NAME
    del physics.settings['frequency']
    bus = next(feature for feature in physics.features if feature.type == 'solid_conductor')
    bus.params.update({'waveform': 'sine', 'frequency': BUS_FREQUENCY, 'phase': _BUS_PHASE, 'offset': _BUS_OFFSET})
    spec.geometry.append(GeometrySpec('inside', 'point', dict(zip('xyz', _BUS_POINT))))
    physics.features += [FeatureSpec('density', 'probe', ['inside'], {'component': 'J_abs'}),
                         FeatureSpec('harmonics', 'harmonic_analysis', [],
                                     {'period': 0.0, 'n_harmonics': 1, 'field': 'J_x'})]
    spec.study = _study(1)
    spec.derived_values = [_scalar_value(_LOSS_VALUE, 'eddy_loss'), _scalar_value(_INPUT_VALUE, 'input_energy'),
                           _scalar_value(_EDDY_VALUE, 'eddy_energy'),
                           DerivedValueSpec(_SAMPLE_VALUE, f'{_MAGNETIC}_J_x', ['bus'], 'mean'),
                           DerivedValueSpec(_MEAN_VALUE, f'{_MAGNETIC}_harmonic_dc', ['bus'], 'mean')]
    return spec


def _check_conductor(results_by_name):
    """Per drive: V_1 / I_1 against the AC impedance, the held drive, V_0 = R I_0, the eddy loss R I_0^2 + the AC loss
    per |I|^2, input = eddy energy; phi0 is linear along x, so the volume mean of J_x is I / cross-section: at the
    shown sample t = T and for the mean (harmonic_dc); the |J| probe at T against its harmonics."""
    checks = SubChecks()
    reference = results_by_name['ac'].result(_MAGNETIC, 'bus')
    impedance = result_impedance(reference)
    loss = _derived(results_by_name['ac'], _POWER_VALUE) / abs(complex_result(reference, 'current')) ** 2
    resistance = BUS_SIZE[0] / (BUS_SIGMA * BUS_SIZE[1] * BUS_SIZE[2])
    turn = cmath.exp(1j * math.radians(_BUS_PHASE))
    for drive, amplitude in (('voltage', BUS_VOLTAGE), ('current', BUS_CURRENT)):
        results = results_by_name[drive]
        phasors = {name: _phasors(results, f'bus_{name}') for name in ('current', 'voltage')}
        current, voltage = phasors['current'], phasors['voltage']
        measured = voltage[1] / current[1]
        checks.add_error(f'{drive}_impedance', abs(measured - impedance) / abs(impedance), _BUS_AC_TOLERANCE,
                         measured=[measured.real, measured.imag], expected=[impedance.real, impedance.imag])
        held = phasors[drive]
        checks.add_error(f'{drive}_held', max(abs(held[1] + 1j * amplitude * turn),
                                              abs(held[0] - _BUS_OFFSET * amplitude)) / amplitude,
                         _BUS_EXACT_TOLERANCE)
        checks.add_relative(f'{drive}_dc_resistance', voltage[0] / current[0], resistance, _BUS_EXACT_TOLERANCE)
        checks.add_relative(f'{drive}_eddy_loss', _derived(results, _LOSS_VALUE),
                            resistance * current[0] ** 2 + loss * abs(current[1]) ** 2, _BUS_AC_TOLERANCE)
        checks.add_relative(f'{drive}_balance', _derived(results, _INPUT_VALUE), _derived(results, _EDDY_VALUE),
                            _BUS_EXACT_TOLERANCE)
        section = BUS_SIZE[1] * BUS_SIZE[2]
        checks.add_relative(f'{drive}_sample_density', _derived(results, _SAMPLE_VALUE),
                            (current[0] + current[1].real) / section, _BUS_FIELD_TOLERANCE)
        checks.add_relative(f'{drive}_mean_density', _derived(results, _MEAN_VALUE), current[0] / section,
                            _BUS_FIELD_TOLERANCE)
        density = _phasors(results, 'density')
        checks.add_relative(f'{drive}_probe', last_value(results, _MAGNETIC, 'density'),
                            density[0] + density[1].real, _BUS_FIELD_TOLERANCE)
    return checks.result(resistance=resistance)


# ---- magnetic_periodic_3d_sector ----
# one antiperiodic 90 deg pole about the z edge, 2 x 2 x 2 cubes numbered at random (tied faces in every node order:
# two-entry rows of P), insulation all around: a copper block across the cuts, a saturating iron cube on one cut and a
# current-driven bar from z_lo to z_hi off the cuts, against the four poles
_SECTOR_CELL, _SECTOR_CELLS = 4e-3, 2              # m, cubes per axis
_SECTOR_SIGMA, _SECTOR_FREQUENCY = 5.8e7, 500.0    # S/m, Hz: skin depth 3 mm
_SECTOR_MU, _SECTOR_POLARIZATION = 100.0, 0.2      # iron: H at the knee 1.6 kA/m
_SECTOR_CURRENT, _SECTOR_OFFSET = 100.0, 0.5       # A, dc x the amplitude: H ~ 5 kA/m around the bar, all orders
_SECTOR_HIGHEST = 2
_SECTOR_GAUGE = 1e-6                               # gauge_regularization of the full box
_SECTOR_NEWTON = 1e-10
_SECTOR_TOLERANCE = 1e-7       # one discrete problem solved twice to _SECTOR_NEWTON (gauge conditioning)


def _sector_physics(mesh, signs, condition, gauge):
    """The solved model of len(signs) poles with alternating bar currents, showing t = T."""
    from ...fem.domain3d import TetrahedronDomain
    from .selftests_periodic_symmetry import _assign, _copy_mask
    from .solver_transient_fem3d import MagneticTransientFEMPhysics3D
    from .waveforms import Waveform
    copies = len(signs)
    x, y, z = np.floor(mesh.centroids().reshape(copies, -1, 3)[0] / _SECTOR_CELL).astype(int).T   # the drawn pole
    bar = (x == 1) & (y == 1)
    block, iron = (x == 0) & (y == 0) & (z == 0), (x == 1) & (y == 0) & (z == 0)
    arrays = {f'mu_dc_{axis}{axis}': np.where(iron, _SECTOR_MU, 1.0) for axis in 'xyz'}
    arrays.update({f'sigma_dc_{axis}{axis}': np.where(bar | block, _SECTOR_SIGMA, 0.0) for axis in 'xyz'})
    arrays['saturation_polarization'] = np.where(iron, _SECTOR_POLARIZATION, 0.0)
    domain = TetrahedronDomain(mesh, backend='cpu')
    _assign(domain, {name: np.tile(values, copies).astype(np.float32) for name, values in arrays.items()})
    physics = MagneticTransientFEMPhysics3D(domain, 1.0 / _SECTOR_FREQUENCY, gauge_regularization=gauge)
    if condition is not None:
        physics.add_periodic_condition(condition)
    waveform = Waveform('sine', _SECTOR_FREQUENCY, _BUS_PHASE, _SECTOR_OFFSET)
    for index, sign in enumerate(signs):
        physics.add_solid_conductor(f'bar{index}', _copy_mask(bar, index, copies), 'z_lo', 'z_hi', 'current',
                                    sign * _SECTOR_CURRENT, waveform)
    physics.finalize()
    physics.solve_periodic_steady_state({'highest_order': _SECTOR_HIGHEST, 'n_samples': 1,
                                         'newton_tolerance': _SECTOR_NEWTON})
    physics.select_periodic_sample(1)
    return physics


def _check_sector(_):
    """B and J per element at t = T turned by the copy's map x its sign, the bars' voltages x the sign, the period's
    energy, eddy loss and input energy (x 4) of the pole against the full box."""
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh
    from ...fem.periodic_constraints import SymmetryMap
    from ...fem.selftests_periodic_constraints import renumbered_mesh
    from .periodic import periodic_condition
    from .selftests_periodic_symmetry import _error, _merged
    side = _SECTOR_CELLS * _SECTOR_CELL
    drawn = structured_box_mesh(*[np.linspace(0.0, side, _SECTOR_CELLS + 1)] * 3)
    turn = SymmetryMap('rotation', angle=0.5 * math.pi, centre=(0.0, 0.0, 0.0), axis=2)
    maps, signs = [None] + [turn.power(index) for index in range(1, 4)], (1.0, -1.0, 1.0, -1.0)
    points, tets = _merged(drawn.points, drawn.tets.astype(np.int64), maps, _SECTOR_CELL)
    full_mesh = renumbered_mesh(build_tetrahedron_mesh(points, tets, window=(-side, -side, 0.0, side, side, side)), 3)
    mesh = renumbered_mesh(drawn, 7)
    condition = periodic_condition('pole', ['x_lo'], {
        'source_face': 'y_lo', 'periodicity': 'antiperiodic', 'transform': 'rotation', 'sector_angle': 90.0,
        'axis': 'z'}, mesh.window)
    # the gauge term is gauge nu0 / (mu_e (window diagonal)^2): scaled by 3 / 9, so that both hold the same one
    pole = _sector_physics(mesh, signs[:1], condition, _SECTOR_GAUGE / 3.0)
    full = _sector_physics(full_mesh, signs, None, _SECTOR_GAUGE)

    def vectors(physics, field):
        return np.stack([physics._element_values[f'{field}_{axis}'] for axis in 'xyz'], axis=1)

    checks = SubChecks()
    second = pole._reduction.second
    pairs = 0 if second is None else int(second[0].size)
    checks.add('two_term_ties', pairs > 0, pairs)
    potential = np.linalg.norm(full._steady_state.A, axis=1)
    checks.add_bound('second_harmonic', potential[2] / potential[1], 1e-4, at_least=True)   # the iron saturates
    for field in 'BJ':
        values = vectors(pole, field)
        expected = np.concatenate([sign * (values if symmetry is None else symmetry.vectors(values))
                                   for symmetry, sign in zip(maps, signs)])
        checks.add_error(f'{field}_elements', _error(vectors(full, field), expected), _SECTOR_TOLERANCE)
    checks.add_error('voltages', _error([bar.voltage for bar in full.conductors],
                                        [sign * pole.conductors[0].voltage for sign in signs]), _SECTOR_TOLERANCE)
    pole_scalars, full_scalars = pole.scalars(), full.scalars()
    for name in ('energy', 'eddy_loss', 'input_energy'):
        checks.add_relative(name, pole_scalars[name], full_scalars[name], _SECTOR_TOLERANCE)
    return checks.result(elements=[int(mesh.n_elements), int(full_mesh.n_elements)])


PERIODIC_3D_CASES = (
    SelfTestCase(
        name='magnetic_periodic_3d_linear_ac',
        label='Periodic steady state 3D: coil with a conducting core against magnetic_fields_ac_3d',
        description=('periodic_steady_state (harmonic balance) of magnetic_fields_transient_3d on the '
                     'magnetic_ac_3d_coil_inductance layout (linear edge elements, '
                     f'{COARSE_COIL_CELL * 1e6:g} um Kuhn cubes) with core and winding at {_SIGMA:g} S/m, '
                     f'{_FREQUENCY:g} Hz: V / I and the eddy loss per |I|^2 of the coil driven by a sine current '
                     f'({_CURRENT:g} A) and by a voltage ({_VOLTAGE:g} V sine with a dc offset {_OFFSET:g}) against '
                     f'magnetic_fields_ac_3d on the same mesh, tolerance {_AC_TOLERANCE:g} (the same system per order '
                     f'but for the gauge scaling); the dc current against V_0 / R ({_DC_TOLERANCE:g}). Tolerances '
                     'uncalibrated.'),
        specs=lambda: {drive: _linear_spec(drive) for drive in ('ac', 'current', 'voltage')}, check=_check_linear),
    SelfTestCase(
        name='magnetic_periodic_3d_saturating',
        label='Periodic steady state 3D: saturating layer in a uniform sine field',
        description=('periodic_steady_state (odd harmonics to '
                     f'{_HIGHEST}) of the magnetic_transient_3d_saturation layer (mu_dc {_SAT_PERMEABILITY:g}, '
                     f'saturation_polarization {_SAT_POLARIZATION:g} T, H0 {_SAT_FIELD:g} A/m, {_SAT_FREQUENCY:g} Hz): '
                     'H_x is uniform, so the (H, B) samples of the B-H loop lie on the closed curve '
                     f'({_LAW_TOLERANCE:g}), the harmonics of H are those of the applied field, the probe table those '
                     f'of the B samples and the work per period is 0 ({_FIELD_TOLERANCE:g}); with '
                     f'{_IRON_SIGMA:g} S/m the input energy per period equals the eddy loss '
                     f'({_BALANCE_TOLERANCE:g}: aliasing). Tolerances uncalibrated.'),
        specs=lambda: {'insulating': _saturating_spec(False), 'conducting': _saturating_spec(True)},
        check=_check_saturating),
    SelfTestCase(
        name='magnetic_periodic_3d_solid_conductor',
        label='Periodic steady state 3D: solid conductor with terminals against magnetic_fields_ac_3d',
        description=('periodic_steady_state of a quarter of the magnetic_ac_3d_solid_conductor busbar (symmetry and '
                     f'antisymmetry plane: current and voltage factor 2) at {BUS_FREQUENCY:g} Hz, driven by an offset '
                     'sine voltage and by an offset sine current: V / I and the ac part of the eddy loss against '
                     f'magnetic_fields_ac_3d on the same mesh ({_BUS_AC_TOLERANCE:g}), the drives held, V_0 / I_0 = L '
                     f'/ (sigma W d) and input = eddy energy ({_BUS_EXACT_TOLERANCE:g}), the mean J_x = I / (W d) of '
                     'the shown sample and of the harmonic analysis, a |J| probe against its harmonics '
                     f'({_BUS_FIELD_TOLERANCE:g}: float32). Tolerances uncalibrated.'),
        specs=lambda: {drive: _conductor_spec(drive) for drive in ('ac', 'voltage', 'current')},
        check=_check_conductor),
    SelfTestCase(
        name='magnetic_periodic_3d_sector',
        label='Periodic steady state 3D: antiperiodic sector vs the full box',
        description=(f'CPU, scripted: harmonic balance (orders 0 to {_SECTOR_HIGHEST}) of one 90 deg antiperiodic pole '
                     f'({_SECTOR_CELLS} cubes of {_SECTOR_CELL * 1e3:g} mm per axis, nodes numbered at random, '
                     'quadratic edge elements) with a copper block across the cuts, a saturating iron cube on a cut '
                     f'and a bar with a set current ({_SECTOR_CURRENT:g} A sine with an offset at '
                     f'{_SECTOR_FREQUENCY:g} Hz), against the full box of its four copies with alternating currents: B '
                     'and J per element, the bar voltages, energy, eddy loss and input energy (x 4) agree within '
                     f'{_SECTOR_TOLERANCE:g} (uncalibrated: one discrete problem solved twice).'),
        specs=lambda: {}, check=_check_sector, max_wall_time=60.0),
)
