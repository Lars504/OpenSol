"""Model-run self-tests of piezoelectric solid_mechanics on triangle meshes (piezo_triangles.py) and of the elastic PML
of a piezoelectric solid (triangles and tetrahedra): static charges against closed forms and the tensor mesh, the
admittance and the short / open modes of a lossy resonator with and without a load resistor, a stiffened wave and a
leaky cavity into the PML, the harmonic admittances of an electrode grating against its three-finger supercell, a
voltage ramp stepped in time and the prestress of a voltage. definition / definition3d register them."""
# Tolerances: from the estimates beside them, uncalibrated.
import math

import numpy as np

from ...core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                             SelfTestCase)
from ...model.selftest_helpers import (cpu_defaults, float32_value, lithium_niobate_entry, max_relative_error,
                                     scaled_worst_result)
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_SOLID = 'solid'
_TYPE_2D, _TYPE_3D = 'solid_mechanics', 'solid_mechanics_3d'
_TABLE = 'modes'
# ---- the bar: 10 x 1 mm of 0.5 mm triangles (P2), nu = 0, rollers on y_lo / y_hi: every field depends on x only.
# c = E, h = e / eps, c_D = c + e^2 / eps (e^2 / (eps c) = 0.254), k_t^2 = e^2 / (eps c_D) = 0.203, v_D = sqrt(c_D /
# rho)
_LENGTH, _WIDTH, _CELL = 10e-3, 1e-3, 0.5e-3   # m
_YOUNGS = float32_value(100e9)   # Pa
_PIEZO = 1.5                     # C/m^2, piezo_e11 (float32-exact)
_EPS_DC = 10.0
_DENSITY = 2048.0                # kg/m^3 (float32-exact)
_EPS = EPS0 * _EPS_DC
_STIFFENED = _YOUNGS + _PIEZO ** 2 / _EPS
_SPEED = math.sqrt(_STIFFENED / _DENSITY)
_COUPLING = _PIEZO ** 2 / (_EPS * _STIFFENED)


def _bar_material(**changes):
    return {'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0, 'rho': _DENSITY, 'piezo_e11': _PIEZO, 'eps_dc': _EPS_DC,
            **changes}


def _electrode(name, face, connection='voltage', **values):
    return FeatureSpec(name, 'electrode', [face], {'connection': connection, **values})


def _triangle_spec(title, size, materials, features, study, cell=_CELL, settings=None, geometry=(), pml_layers=None):
    layers = {} if pml_layers is None else {'pml_layers': pml_layers}
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_SOLID, _TYPE_2D, settings={'piezoelectric': True, 'discretization': 'quadratic',
                                                         **(settings or {})}, features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=cell, **layers)],
        solver_defaults=cpu_defaults(), study=study)


def _bar_spec(title, study, features, settings=None, **changes):
    return _triangle_spec(title, (_LENGTH, _WIDTH), [MaterialSpec('piezo', properties=_bar_material(**changes),
                                                                  selection=['all'])],
                          [FeatureSpec('rails', 'roller', ['y_lo', 'y_hi']), *features], study, settings=settings)


def _rows(results, name=_TABLE):
    """[{column: value}] of a table result, ascending in frequency."""
    table = results.result(_SOLID, name)
    rows = [dict(zip(table['columns'], row)) for row in table['rows']]
    return sorted(rows, key=lambda row: row['frequency'])


# ---- piezo_triangles_static: linear fields (exact in P2) and a crystal block against the tensor mesh ----
# bar, anchored at x_lo, drive (x_hi) at V: free Q = (eps + e^2 / c) V W / L, floating with charge Q: V = Q / C_free.
# Ring solid (axisymmetric, R x H, poled along z = y, free sides, nu = 0): S_rr = S_tt = e21 E / c, S_zz = e22 E / c, so
# Q = (eps + (2 e21^2 + e22^2) / c) pi R^2 V / H [C]. Crystal: lithium niobate (euler 0, 90, 90), 10 x 5 mm, clamped at
# x_lo, voltage across y: Q per m against bilinear rectangles of 0.25 mm.
_VOLTAGE = 100.0        # V
_CHARGE = 1e-9          # C/m
_RING = (1e-3, 2e-3)    # m, R x H
_RING_PIEZO = {'piezo_e11': 0.0, 'piezo_e21': -0.5, 'piezo_e23': -0.5, 'piezo_e22': _PIEZO}
_BLOCK, _BLOCK_CELL = (10e-3, 5e-3), 0.5e-3
_YZ_EULER = (0.0, 90.0, 90.0)   # x = crystal Z, sagittal plane
_STATIC_TOLERANCES = {'closed form': 1e-6, 'tensor mesh': 5e-3}   # float32-exact constants; the Q1 / P2 meshes


def _crystal_spec(triangles):
    crystal = MaterialSpec('crystal', dispersion=[lithium_niobate_entry(_YZ_EULER, plane='sagittal')],
                           selection=['all'])
    features = [FeatureSpec('clamp', 'fixed', ['x_lo']), _electrode('ground', 'y_lo'),
                _electrode('drive', 'y_hi', voltage=_VOLTAGE)]
    study = StudySpec(type=STATIONARY_STUDY)
    if triangles:
        return _triangle_spec('piezoelectric crystal block on triangles', _BLOCK, [crystal], features, study,
                              cell=_BLOCK_CELL)
    return ModelSpec(title='Self-test: piezoelectric crystal block on rectangles',
                     domain=DomainSpec(size_x=_BLOCK[0], size_y=_BLOCK[1]), materials=[crystal],
                     physics=[PhysicsSpec(_SOLID, _TYPE_2D, settings={'piezoelectric': True}, features=features)],
                     mesh=MeshSpec(mode='uniform', dx=0.5 * _BLOCK_CELL), solver_defaults=cpu_defaults(), study=study)


def _static_specs():
    static = StudySpec(type=STATIONARY_STUDY)
    anchor, ground = FeatureSpec('anchor', 'roller', ['x_lo']), _electrode('ground', 'x_lo')
    ring = _triangle_spec(
        'poled piezoelectric ring solid (axisymmetric)', _RING,
        [MaterialSpec('piezo', properties=_bar_material(**_RING_PIEZO), selection=['all'])],
        [FeatureSpec('anchor', 'roller', ['y_lo']), _electrode('ground', 'y_lo'),
         _electrode('drive', 'y_hi', voltage=_VOLTAGE)], static, settings={'geometry': 'axisymmetric'})
    return {'free': _bar_spec('piezoelectric bar under voltage (triangles)', static,
                              [anchor, ground, _electrode('drive', 'x_hi', voltage=_VOLTAGE)]),
            'floating': _bar_spec('charged floating electrode (triangles)', static,
                                  [anchor, ground, _electrode('drive', 'x_hi', 'floating', charge=_CHARGE)]),
            'ring': ring, 'crystal': _crystal_spec(True), 'crystal_tensor': _crystal_spec(False)}


def _check_static(results_by_name):
    capacitance = (_EPS + _PIEZO ** 2 / _YOUNGS) * _WIDTH / _LENGTH
    radius, height = _RING
    ring = ((_EPS + (2.0 * _RING_PIEZO['piezo_e21'] ** 2 + _PIEZO ** 2) / _YOUNGS) * math.pi * radius ** 2 / height
            * _VOLTAGE)
    drive = {name: results.result(_SOLID, 'drive') for name, results in results_by_name.items()}
    expected = {'free Q': (drive['free']['Q'], capacitance * _VOLTAGE),
                'free ground Q': (results_by_name['free'].result(_SOLID, 'ground')['Q'], -capacitance * _VOLTAGE),
                'floating V': (drive['floating']['V'], _CHARGE / capacitance), 'ring Q': (drive['ring']['Q'], ring)}
    errors = {name: max_relative_error(value, reference, reference) for name, (value, reference) in expected.items()}
    tolerances = dict.fromkeys(errors, _STATIC_TOLERANCES['closed form'])
    reference = drive['crystal_tensor']['Q']
    errors['crystal Q'] = abs(drive['crystal']['Q'] / reference - 1.0)
    tolerances['crystal Q'] = _STATIC_TOLERANCES['tensor mesh']
    return scaled_worst_result(errors, tolerances, crystal_Q=[drive['crystal']['Q'], reference])


# ---- piezo_triangles_resonator: the bar free at both ends, driven through its length ----
# Y = j omega C0* / (1 - k*^2 tan(theta) / theta), theta = omega L / (2 v_D*), with c* = c (1 + j eta), eps* = eps (1 -
# j tan delta), c_D* = c* + e^2 / eps*, k*^2 = e^2 / (eps* c_D*), C0* = eps* W / L. A resistor R (1 m of depth) from the
# x_lo electrode to ground in series: Y / (1 + R Y). Lossless modes: open f_a = v_D / (2 L), short tan(theta) = theta /
# k^2.
_LOSS, _TAN_DELTA = 1.0 / 64.0, 1.0 / 128.0
_LOAD = 5e4                                    # Ohm
_RESONANCE_FACTORS = (0.6, 0.9, 1.0, 1.2)      # x f_a
_ADMITTANCE_TOLERANCE = 1e-4                   # Q ~ 1 / eta x the P2 dispersion of 20 elements per half wavelength
_MODE_TOLERANCE = 1e-5


def _open_frequency():
    return _SPEED / (2.0 * _LENGTH)


def _short_frequency():
    """Lowest root of tan(theta) = theta / k_t^2 by bisection [Hz]."""
    low, high = 0.5, 0.5 * math.pi - 1e-12
    for _ in range(100):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if math.tan(middle) * _COUPLING < middle else (low, middle)
    return 0.5 * (low + high) * _SPEED / (math.pi * _LENGTH)


def _expected_admittance(frequency):
    omega = 2.0 * math.pi * frequency
    stiffness, eps = _YOUNGS * (1.0 + 1j * _LOSS), _EPS * (1.0 - 1j * _TAN_DELTA)
    stiffened = stiffness + _PIEZO ** 2 / eps
    theta = 0.5 * omega * _LENGTH / np.sqrt(stiffened / _DENSITY)
    coupling = _PIEZO ** 2 / (eps * stiffened)
    return 1j * omega * eps * _WIDTH / _LENGTH / (1.0 - coupling * np.tan(theta) / theta)


def _resonator_specs():
    sweep = StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={
        'frequencies': [factor * _open_frequency() for factor in _RESONANCE_FACTORS]})
    modes = StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1})
    losses = {'mechanical_loss_factor': _LOSS, 'dielectric_loss_tangent': _TAN_DELTA}
    drive, ground = _electrode('drive', 'x_hi', voltage=1.0), _electrode('ground', 'x_lo')
    admittance = FeatureSpec('admittance', 'admittance', [], {'electrode': 'drive'})
    target = {'target_frequency': 0.95 * _open_frequency()}
    table = FeatureSpec(_TABLE, 'resonance_table')
    return {'driven': _bar_spec('piezoelectric resonator', sweep, [ground, drive, admittance], **losses),
            'loaded': _bar_spec('piezoelectric resonator with a load resistor', sweep, [
                _electrode('load', 'x_lo', 'resistive_load', load_resistance=_LOAD), drive, admittance], **losses),
            'short': _bar_spec('short-circuit mode of a resonator', modes, [ground, drive, table], settings=target),
            'open': _bar_spec('open-circuit mode of a resonator', modes, [
                ground, _electrode('drive', 'x_hi', 'floating'), table], settings=target)}


def _measured_admittance(results):
    result = results.result(_SOLID, 'admittance')
    series = result['series']
    return np.asarray(result['x'], dtype=np.float64), np.asarray(series['re']) + 1j * np.asarray(series['im'])


def _check_resonator(results_by_name):
    errors, tolerances, details = {}, {}, {}
    for run, load in (('driven', 0.0), ('loaded', _LOAD)):
        frequencies, measured = _measured_admittance(results_by_name[run])
        expected = _expected_admittance(frequencies)
        expected = expected / (1.0 + load * expected)
        errors[f'{run} Y'] = float(np.max(np.abs(measured / expected - 1.0)))
        errors[f'{run} points'] = abs(frequencies.size - len(_RESONANCE_FACTORS))
        tolerances[f'{run} Y'], tolerances[f'{run} points'] = _ADMITTANCE_TOLERANCE, 0.5
        details[run] = {'abs': np.abs(measured).tolist(), 'abs_expected': np.abs(expected).tolist()}
    for run, expected in (('short', _short_frequency()), ('open', _open_frequency())):
        measured = _rows(results_by_name[run])[0]['frequency']
        errors[f'{run} mode'], tolerances[f'{run} mode'] = abs(measured / expected - 1.0), _MODE_TOLERANCE
        details[f'{run} mode'] = [measured, expected]
    return scaled_worst_result(errors, tolerances, **details)


# ---- piezo_pml_2d / piezo_pml_3d: a stiffened wave and a leaky cavity into the PML ----
# The far end carries no charge, so D = 0 along the whole bar and phi = h u moves with it: the wave runs at v_D with
# impedance Z = rho v_D (the elastic one is 11 % lower). Driven: u = U0 on x_lo, support work W = F U0 = j omega Z A
# U0^2 (a reflection r changes it by ~2 r). Cavity: the first L clamped at x_lo, then a non-piezoelectric 4 E to 2 L and
# the PML: tan(k L) = j r, r = Z / Z_out: f_n = n v_D / (2 L), Q_n = n pi / (2 atanh r). Target 1.5 f_1:
# nearer f_1 the overdamped n = 0 mode replaces f_2. The PML reflects R^(f / target) and the leaky wave grows on the
# way there and back (x 3.5 at Q ~ 2.5), so the cavity takes a smaller R.
_PML_LAYERS = 16
_PML_AMPLITUDE = 1e-10            # m
_PML_WAVELENGTH = 5e-3            # m, at the target frequency
_PML_REFLECTION = {'driven': 1e-4, 'cavity': 1e-6}
_PML_TOLERANCES = {'work': 1e-2, 'frequency': 2e-3, 'Q': 3e-2}


def _pml_spec(three_d, run):
    side = _CELL if three_d else 2.0 * _CELL
    cavity = run == 'cavity'
    length = 2.0 * _LENGTH if cavity else _LENGTH
    sides = ['y_lo', 'y_hi', 'z_lo', 'z_hi'] if three_d else ['y_lo', 'y_hi']
    target = 1.5 * _open_frequency() if cavity else _SPEED / _PML_WAVELENGTH
    settings = {'piezoelectric': True, 'discretization': 'quadratic', 'target_frequency': target, 'pml_x_hi': True,
                'pml_cells': _PML_LAYERS, 'pml_reflection': _PML_REFLECTION[run]}
    features = [FeatureSpec('sides', 'roller', sides), _electrode('ground', 'x_lo')]
    cross = {'y0': 0.0, 'y1': side, **({'z0': 0.0, 'z1': side} if three_d else {})}
    kind = 'box' if three_d else 'rectangle'
    materials, geometry = [MaterialSpec('piezo', properties=_bar_material(), selection=['all'])], []
    if cavity:
        geometry = [GeometrySpec('outside', kind, {'x0': _LENGTH, 'x1': length, **cross})]
        materials.append(MaterialSpec('stiff', properties={'youngs_modulus': 4.0 * _YOUNGS, 'poisson_ratio': 0.0,
                                                           'rho': _DENSITY, 'piezo_e11': 0.0, 'eps_dc': _EPS_DC},
                                      selection=['outside']))
        features += [FeatureSpec('clamp', 'fixed', ['x_lo']), FeatureSpec(_TABLE, 'resonance_table')]
        study = StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 2})
    else:
        features.append(FeatureSpec('drive', 'displacement', ['x_lo'], {'u_x': _PML_AMPLITUDE}))
        study = StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [target, 1.5 * target]})
    mesh_kind = TETRAHEDRON_MESH if three_d else TRIANGLE_MESH
    return ModelSpec(
        title=f"Self-test: piezoelectric bar into an elastic PML, {run} ({'3D' if three_d else '2D'})",
        domain=DomainSpec(size_x=length, size_y=side, **({'size_z': side} if three_d else {})), geometry=geometry,
        materials=materials,
        physics=[PhysicsSpec(_SOLID, _TYPE_3D if three_d else _TYPE_2D, settings=settings, features=features)],
        meshes=[MeshSpec(name='mesh', kind=mesh_kind, mode='uniform', dx=_CELL,
                         **({'mesher': 'builtin'} if three_d else {'pml_layers': _PML_LAYERS}))],
        solver_defaults=cpu_defaults(), study=study)


def _pml_specs(three_d):
    return {run: _pml_spec(three_d, run) for run in ('driven', 'cavity')}


def _check_pml(results_by_name, three_d):
    area = _CELL ** 2 if three_d else 2.0 * _CELL
    errors, tolerances, details = {}, {}, {}
    table = results_by_name['driven'].result(_SOLID, 'drive')
    rows = [dict(zip(table['columns'], row)) for row in table['rows']]
    errors['driven points'], tolerances['driven points'] = abs(len(rows) - 2), 0.5
    for index, row in enumerate(rows):
        expected = 2j * math.pi * row['frequency'] * _DENSITY * _SPEED * area * _PML_AMPLITUDE ** 2
        measured = complex(row['W_re'], row['W_im'])
        errors[f'work {index}'] = abs(measured / expected - 1.0)
        tolerances[f'work {index}'] = _PML_TOLERANCES['work']
        details[f'work {index}'] = [measured.real, measured.imag, expected.imag]
    ratio = math.sqrt(_STIFFENED / (4.0 * _YOUNGS))
    rows = _rows(results_by_name['cavity'])
    errors['cavity modes'], tolerances['cavity modes'] = abs(len(rows) - 2), 0.5
    for order, row in enumerate(rows[:2], start=1):
        expected = (order * _open_frequency(), order * math.pi / (2.0 * math.atanh(ratio)))
        errors[f'f {order}'] = abs(row['frequency'] / expected[0] - 1.0)
        errors[f'Q {order}'] = abs(row['q_factor'] / expected[1] - 1.0)
        tolerances[f'f {order}'], tolerances[f'Q {order}'] = _PML_TOLERANCES['frequency'], _PML_TOLERANCES['Q']
        details[f'cavity {order}'] = [row['frequency'], row['q_factor'], *expected]
    return scaled_worst_result(errors, tolerances, **details)


# ---- piezo_grating_superposition: one period at k against three periods ----
# Lithium niobate layer (euler 0, 90, 90) 4 um thick on a grounded clamped base, one finger (its top strip made one
# equipotential) per 4 um period. A single driven finger in a periodic array of three (the others at 0 V) is the mean of
# the phased drives k_m = 2 pi m / (3 p): Y_1 = (Y(0) + 2 Y(k_1)) / 3, Y(-k) = Y(k) by reciprocity. The shorted modes of
# the cell at k_1 are modes of the three-period cell at k = 0. Identities where the mesh repeats.
_PERIOD, _DEPTH, _GRATING_CELL = 4e-6, 4e-6, 0.5e-6   # m
_GRATING_FREQUENCY = 3e8                              # Hz
_GRATING_PERIODS = 3
_GRATING_LOSS = 0.1         # broad resonances: the admittance is not sensitive to a small shift of them
_GRATING_TOLERANCE = 2e-2   # an unrepeated triangle pattern differs by its discretisation error, a repeated one ~1e-6
_GRATING_CONTRAST = 0.05    # Y(k_1) must differ from Y(0) by more, or the test shows nothing


def _grating_spec(periods, order, modes=0):
    """`periods` fingers per cell at bloch_kx = 2 pi order / (3 p); the first finger driven (modes: all shorted)."""
    fingers = [GeometrySpec(f'finger{index}', 'rectangle', {
        'x0': (index + 0.25) * _PERIOD, 'x1': (index + 0.75) * _PERIOD, 'y0': _DEPTH - _GRATING_CELL, 'y1': _DEPTH})
        for index in range(periods)]
    features = [FeatureSpec('base', 'fixed', ['y_lo']), _electrode('ground', 'y_lo')]
    features += [FeatureSpec(f'e{index}', 'electrode_domain', [f'finger{index}'],
                             {'connection': 'voltage', 'voltage': 0.0 if index else 1.0}) for index in range(periods)]
    features.append(FeatureSpec(_TABLE, 'resonance_table') if modes
                    else FeatureSpec('admittance', 'admittance', [], {'electrode': 'e0'}))
    study = (StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': modes}) if modes
             else StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [_GRATING_FREQUENCY]}))
    crystal = MaterialSpec('crystal', properties={} if modes else {'mechanical_loss_factor': _GRATING_LOSS},
                           dispersion=[lithium_niobate_entry(_YZ_EULER, plane='sagittal')], selection=['all'])
    return _triangle_spec(
        f'electrode grating, {periods} period(s), phase order {order}', (periods * _PERIOD, _DEPTH), [crystal],
        features, study, cell=_GRATING_CELL, geometry=fingers,
        settings={'periodic_x': True, 'bloch_kx': 2.0 * math.pi * order / (_GRATING_PERIODS * _PERIOD)})


def _grating_specs():
    return {'k0': _grating_spec(1, 0), 'k1': _grating_spec(1, 1), 'super': _grating_spec(_GRATING_PERIODS, 0),
            'k1_modes': _grating_spec(1, 1, modes=1), 'super_modes': _grating_spec(_GRATING_PERIODS, 0, modes=6)}


def _check_grating(results_by_name):
    uniform, phased, single = (complex(_measured_admittance(results_by_name[run])[1][0])
                               for run in ('k0', 'k1', 'super'))
    expected = (uniform + 2.0 * phased) / _GRATING_PERIODS
    mode = _rows(results_by_name['k1_modes'])[0]['frequency']
    modes = [row['frequency'] for row in _rows(results_by_name['super_modes'])]
    contrast = abs(phased / uniform - 1.0)
    errors = {'admittance': abs(single / expected - 1.0),
              'modes': min(abs(value / mode - 1.0) for value in modes),
              'contrast': 0.0 if contrast > _GRATING_CONTRAST else math.inf}
    tolerances = {'admittance': _GRATING_TOLERANCE, 'modes': _GRATING_TOLERANCE, 'contrast': 1.0}
    return scaled_worst_result(errors, tolerances, Y_k0=[uniform.real, uniform.imag], Y_k1=[phased.real, phased.imag],
                               Y_super=[single.real, single.imag], mode_k1=mode, modes_super=modes, contrast=contrast)


# ---- piezo_voltage_ramp: V = r t on the bar held at x_lo, from rest ----
# D is uniform, the free end sends a wave of velocity h D / Z into the bar and V = q L / eps + h u(L), so until the wave
# comes back (t < 2 L / v_D) q' = (eps / L) r + kappa q, kappa = k_t^2 v_D / L: Q(t) = W eps r (exp(kappa t) - 1) /
# (kappa L). At the end the motion adds 22 % to the clamped charge eps V W / L.
_RAMP = 1e6                        # V/s, = the expression of the drive
_RAMP_STEP, _RAMP_DURATION = 2e-8, 2.4e-6   # s (2 L / v_D = 2.56 us)
_RAMP_TOLERANCE = 5e-3
_SUM_TOLERANCE = 1e-9


def _ramp_specs():
    return {'ramp': _bar_spec(
        'piezoelectric bar under a voltage ramp', StudySpec(type=TIME_DEPENDENT_STUDY,
                                                            settings={'duration': _RAMP_DURATION}),
        [FeatureSpec('anchor', 'roller', ['x_lo']), _electrode('ground', 'x_lo'),
         _electrode('drive', 'x_hi', voltage='1e6*t'),
         FeatureSpec('signal', 'electrode_signal', [], {'electrode': 'drive'})],
        settings={'time_integration': 'newmark', 'time_step': _RAMP_STEP})}


def _check_ramp(results_by_name):
    results = results_by_name['ramp']
    signal = results.result(_SOLID, 'signal')
    times = np.asarray(signal['x'], dtype=np.float64)
    voltage, charge, current = (np.asarray(signal['series'][name], dtype=np.float64)
                                for name in ('voltage', 'charge', 'current'))
    rate = _COUPLING * _SPEED / _LENGTH
    expected = _WIDTH * _EPS * _RAMP * np.expm1(rate * times) / (rate * _LENGTH)
    scale = float(np.max(expected))
    errors = {'charge': float(np.max(np.abs(charge - expected))) / scale,
              'voltage': float(np.max(np.abs(voltage - _RAMP * times))) / (_RAMP * _RAMP_DURATION),
              'current integral': abs(float(np.sum(current[1:] * np.diff(times))) - (charge[-1] - charge[0])) / scale,
              'end time': abs(times[-1] / _RAMP_DURATION - 1.0),
              'electrode table': abs(results.result(_SOLID, 'drive')['Q'] - charge[-1]) / scale}
    tolerances = {'charge': _RAMP_TOLERANCE, 'voltage': _SUM_TOLERANCE, 'current integral': _SUM_TOLERANCE,
                  'end time': 0.5 * _RAMP_STEP / _RAMP_DURATION, 'electrode table': _SUM_TOLERANCE}
    return scaled_worst_result(errors, tolerances, charge_end=[float(charge[-1]), float(expected[-1])])


# ---- piezo_voltage_prestress: a clamped beam stressed by a voltage along it ----
# 10 x 0.5 mm, nu = 0, both ends clamped: V blocks S = 0, so T_xx = e V / L everywhere. Its first bending mode with
# stress_stiffening = that of the elastic beam under initial_stress_xx = e V / L (e small: e^2 / (eps c) = 2.8e-5, the
# stiffening by the potential itself), above the unstressed one (tension stiffens, a wrong sign of -e^T E softens).
_BEAM_HEIGHT = 0.5e-3
_BEAM_PIEZO = 1.0 / 64.0           # C/m^2 (float32-exact)
_BEAM_STRESS = 1e8                 # Pa (float32-exact)
_BEAM_TOLERANCE = 2e-4
_BEAM_SHIFT = 0.03                 # least relative rise of f


def _beam_spec(run):
    features = [FeatureSpec('clamps', 'fixed', ['x_lo', 'x_hi']), FeatureSpec(_TABLE, 'resonance_table')]
    properties = _bar_material(piezo_e11=_BEAM_PIEZO)
    if run == 'elastic':
        properties = {name: value for name, value in properties.items() if name not in ('piezo_e11', 'eps_dc')}
        properties['initial_stress_xx'] = _BEAM_STRESS
    else:
        features += [_electrode('ground', 'x_lo'),
                     _electrode('drive', 'x_hi', voltage=_BEAM_STRESS * _LENGTH / _BEAM_PIEZO)]
    return _triangle_spec(f'beam stressed by a voltage, {run}', (_LENGTH, _BEAM_HEIGHT),
                          [MaterialSpec('beam', properties=properties, selection=['all'])], features,
                          StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}),
                          settings={'piezoelectric': run != 'elastic', 'stress_stiffening': run != 'unstressed'})


def _beam_specs():
    return {run: _beam_spec(run) for run in ('voltage', 'elastic', 'unstressed')}


def _check_beam(results_by_name):
    frequency = {run: _rows(results)[0]['frequency'] for run, results in results_by_name.items()}
    shift = frequency['voltage'] / frequency['unstressed'] - 1.0
    errors = {'frequency': abs(frequency['voltage'] / frequency['elastic'] - 1.0),
              'stiffened': 0.0 if shift > _BEAM_SHIFT else math.inf}
    return scaled_worst_result(errors, {'frequency': _BEAM_TOLERANCE, 'stiffened': 1.0}, frequencies=frequency,
                               shift=shift)


_UNITS = ' measured = error = the worst deviation in tolerance units, tolerance 1.'
_PML_DESCRIPTION = (
    'a 1D bar (nu 0, side rollers, no charge at the far end, so D = 0 and the wave runs at the stiffened v_D) into an '
    f'elastic PML on x_hi. Driven (frequency_response): complex work of the support that moves x_lo against j omega '
    f"rho v_D A U0^2 within {_PML_TOLERANCES['work']:g} (a reflection r changes it by 2 r). Cavity (eigenfrequency): "
    'the piezoelectric first half clamped at x_lo beside a stiffer elastic half that leaks into the PML: f_n = n v_D / '
    f"(2 L) within {_PML_TOLERANCES['frequency']:g}, Q_n = n pi / (2 atanh(Z / Z_out)) within "
    f"{_PML_TOLERANCES['Q']:g}. "
    'Pins the stretched coupling and permittivity blocks.' + _UNITS)
PIEZO_TRIANGLES_CASES = (
    SelfTestCase(
        name='piezo_triangles_static', label='Piezoelectric solid on triangles: static charge and voltage',
        description=('Bar in uniaxial strain (free under voltage, charged floating electrode) and an axisymmetric '
                     'poled rod with its hoop coupling: linear fields, Q = C_free V and V = Q / C_free within '
                     f"{_STATIC_TOLERANCES['closed form']:g}; a clamped lithium niobate block (every in-plane "
                     f"constant) against the rectangular-cell solid within {_STATIC_TOLERANCES['tensor mesh']:g}."
                     + _UNITS),
        specs=_static_specs, check=_check_static),
    SelfTestCase(
        name='piezo_triangles_resonator', label='Piezoelectric solid on triangles: admittance and modes of a resonator',
        description=('Free bar with electrodes on its ends, mechanical and dielectric loss: Y = j omega C0 / (1 - '
                     'k_t^2 tan(theta) / theta) with complex constants, and Y / (1 + R Y) with a resistive_load in '
                     f'series, within {_ADMITTANCE_TOLERANCE:g}; the lossless short and open modes (tan(theta) = '
                     f'theta / k_t^2, theta = pi / 2) within {_MODE_TOLERANCE:g}.' + _UNITS),
        specs=_resonator_specs, check=_check_resonator),
    SelfTestCase(
        name='piezo_pml_2d', label='Piezoelectric solid on triangles: elastic PML',
        description='solid_mechanics on triangles: ' + _PML_DESCRIPTION,
        specs=lambda: _pml_specs(False), check=lambda results: _check_pml(results, False)),
    SelfTestCase(
        name='piezo_grating_superposition', label='Piezoelectric electrode grating: Bloch cell against three periods',
        description=('Fingers on a lithium niobate layer: the admittance of one driven finger of a three-period cell '
                     'against (Y(0) + 2 Y(k_1)) / 3 of the one-period cell at k = 0 and 2 pi / (3 p) (complex ties), '
                     f'and its shorted mode at k_1 among those of the three-period cell, within '
                     f'{_GRATING_TOLERANCE:g}; Y(k_1) differs from Y(0) by over {_GRATING_CONTRAST:g}.' + _UNITS),
        specs=_grating_specs, check=_check_grating),
    SelfTestCase(
        name='piezo_voltage_ramp', label='Piezoelectric solid on triangles: voltage ramp in time',
        description=('Newmark steps of a bar held at one end under V = r t: Q(t) = W eps r (exp(kappa t) - 1) / (kappa '
                     f'L), kappa = k_t^2 v_D / L, until the wave returns, within {_RAMP_TOLERANCE:g} of its end value; '
                     f'the sum of the current is the charge within {_SUM_TOLERANCE:g}.' + _UNITS),
        specs=_ramp_specs, check=_check_ramp),
    SelfTestCase(
        name='piezo_voltage_prestress', label='Piezoelectric solid on triangles: modes prestressed by a voltage',
        description=('First bending mode of a clamped beam under the tension e V / L of a voltage along it against the '
                     f'elastic beam with that initial_stress_xx within {_BEAM_TOLERANCE:g}, over {_BEAM_SHIFT:g} above '
                     'the unstressed one.' + _UNITS),
        specs=_beam_specs, check=_check_beam),
)
PIEZO_PML_3D_CASES = (
    SelfTestCase(
        name='piezo_pml_3d', label='Piezoelectric solid on tetrahedra: elastic PML',
        description='solid_mechanics_3d on tetrahedra: ' + _PML_DESCRIPTION,
        specs=lambda: _pml_specs(True), check=lambda results: _check_pml(results, True)),
)
