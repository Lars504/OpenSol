"""Self-tests of magnetic_fields_ac_3d (MagneticACFEMPhysics3D on builtin Kuhn tetrahedra): the skin effect of a
conducting slab in a tangential applied field against the 1D phasor solution (and of a lossy-dielectric slab with
displacement_current), a coil around a permeable core (no conductor): the energy identity W = L I^2 / 4, the half
model cut by its midplane (also in magnetostatics_3d), the inductance against magnetostatics_3d and the cpu vs gpu
backends, the coil in an external circuit, a solid-conductor busbar (DC resistance, drives, skin-effect impedance, the
Poynting identity, a circuit) and the proximity loss of a litz ring in a uniform field; open space by a BEM exterior
(a weakly permeable and a conducting cube, no air drawn, a coil's energy over all space).
The skin slab also with sigma_dc_xx / _yy / _zz all different, driven along x and along y; a scripted quarter model
(periodic_condition, quadratic elements, an interior thin layer) against its full box. Specs built fresh;
registered by definition_ac3d (the busbar and coil builders are reused by selftests_mirror3d and
selftests_transient3d)."""
import cmath
import math

from ...core.constants import EPS0, MU0, TETRAHEDRON_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, last_value, relative_error
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_3d import _box

MAGNETIC_AC_3D_TYPE_NAME = 'magnetic_fields_ac_3d'
_MAGNETIC = 'magnetic'


def _tetrahedra(cell):
    return MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin')


def _ac_spec(title, size, features, cell, materials=(), geometry=(), settings=None, backend='cpu',
             type_name=MAGNETIC_AC_3D_TYPE_NAME):
    """Stationary one-physics model on a builtin tetrahedra mesh (Automatic linear solver)."""
    return ModelSpec(
        title=title,
        domain=DomainSpec(size_x=size[0], size_y=size[1], size_z=size[2]),
        geometry=list(geometry), materials=list(materials),
        physics=[PhysicsSpec(_MAGNETIC, type_name, settings=dict(settings or {}), features=list(features))],
        meshes=[_tetrahedra(cell)], solver_defaults=SolverDefaultsSpec(backend=backend),
        study=StudySpec(type=STATIONARY_STUDY))


_EDDY_LOSS_VALUE = 'P_eddy'   # derived value of the eddy_loss scalar output


def _derived(results, name):
    return float(results.summary()['derived'][name])   # float() also reads 'nan'


# ---- magnetic_ac_3d_slab_skin_effect ----
_SLAB_CELL = 2.5e-4                    # m, Kuhn cubes
_SLAB_SIZE = (5e-4, 5e-4, 8e-3)        # m: 2 x 2 x 32 cubes
_SLAB_RANGE = (2e-3, 6e-3)             # m: the copper slab along z (thickness 4 mm)
_SLAB_SIGMA = 5.8e7                    # S/m
_SLAB_FREQUENCY = 1e3                  # Hz: skin depth 2.09 mm
_SLAB_FIELD = 1e3                      # A/m, applied H_x on both slab sides
_SLAB_TOLERANCES = {'quadratic': 1e-2, 'linear': 3e-2}


def _slab_spec(order, field_axis='x', properties=None):
    """Copper slab between two air layers, H along field_axis ('x' / 'y') applied on z_lo / z_hi, PMC on the
    field_axis faces, insulation on the other transverse faces: the 1D field of an infinite slab in a uniform
    tangential field (H_x: A_y(z), the eddy current along y; H_y: along x). properties: the slab material (default
    sigma_dc _SLAB_SIGMA)."""
    other = {'x': 'y', 'y': 'x'}[field_axis]
    centre = (0.5 * _SLAB_SIZE[0], 0.5 * _SLAB_SIZE[1], 0.5 * sum(_SLAB_RANGE))
    field = {f'H_{axis}': _SLAB_FIELD if axis == field_axis else 0.0 for axis in 'xyz'}
    spec = _ac_spec(
        f'3D eddy currents: copper slab in a tangential field ({order})', _SLAB_SIZE,
        [FeatureSpec('sides', 'perfect_magnetic_conductor', [f'{field_axis}_lo', f'{field_axis}_hi']),
         FeatureSpec('walls', 'magnetic_insulation', [f'{other}_lo', f'{other}_hi']),
         FeatureSpec('applied', 'magnetic_field', ['z_lo', 'z_hi'], field),
         FeatureSpec('centre_B', 'probe', ['centre_point'], {'component': 'B_abs'})],
        _SLAB_CELL, materials=[MaterialSpec('copper', properties=dict(properties or {'sigma_dc': _SLAB_SIGMA}),
                                            selection=['slab'])],
        geometry=[_box('slab', (0.0, 0.0, _SLAB_RANGE[0]), (_SLAB_SIZE[0], _SLAB_SIZE[1], _SLAB_RANGE[1])),
                  GeometrySpec('centre_point', 'point', dict(zip('xyz', centre)))],
        settings={'frequency': _SLAB_FREQUENCY, 'discretization': order})
    spec.derived_values = [DerivedValueSpec(_EDDY_LOSS_VALUE, f'{_MAGNETIC}_eddy_loss', [], GLOBAL_DERIVED_OPERATION)]
    return spec


def _slab_expected(sigma=_SLAB_SIGMA):
    """(eddy loss [W] over the window cross-section, |B| at the slab centre [T], skin depth [m]) of the 1D phasor
    solution with the conductivity sigma along the eddy current: H(z) = H0 cosh(k (z - zc)) / cosh(k d / 2), k = (1 +
    j) / delta; loss per area H0^2 Re(k tanh(k d / 2)) / sigma."""
    omega = 2.0 * math.pi * _SLAB_FREQUENCY
    depth = math.sqrt(2.0 / (omega * MU0 * sigma))
    wavenumber = (1.0 + 1.0j) / depth
    half = 0.5 * (_SLAB_RANGE[1] - _SLAB_RANGE[0])
    per_area = _SLAB_FIELD ** 2 * (wavenumber * cmath.tanh(wavenumber * half)).real / sigma
    return per_area * _SLAB_SIZE[0] * _SLAB_SIZE[1], MU0 * _SLAB_FIELD / abs(cmath.cosh(wavenumber * half)), depth


def _check_slab(results_by_name):
    loss, centre, depth = _slab_expected()
    checks = SubChecks()
    for order, results in results_by_name.items():
        tolerance = _SLAB_TOLERANCES[order]
        checks.add_relative(f'{order}_eddy_loss', _derived(results, _EDDY_LOSS_VALUE), loss, tolerance)
        checks.add_relative(f'{order}_centre_B', last_value(results, _MAGNETIC, 'centre_B'), centre, tolerance)
    return checks.result(skin_depth=depth)


# ---- magnetic_ac_3d_anisotropic_slab ----
# The skin-effect slab with sigma_dc_xx / _yy / _zz all different (no sigma_dc). An applied H_x drives the eddy
# current along y, H_y along x; J_z = 0 in both, so each run's loss and centre field follow ONE component (field_x:
# sigma_yy, field_y: sigma_xx). The 1D losses of the three values are 0.58, 1.57 and 0.15 uW: any permutation of the
# components hands at least one run another value, its loss off by >= 2.7x (the tolerance is 1e-4). sigma_yy is the
# copper of magnetic_ac_3d_slab_skin_effect (the field_x run is that run's layout); the others have larger skin depths,
# so the same cubes resolve them better.
_ANISOTROPIC_SIGMA = {'x': _SLAB_SIGMA / 4.0, 'y': _SLAB_SIGMA, 'z': _SLAB_SIGMA / 16.0}   # S/m: delta 4.2, 2.1, 8.4 mm
_ANISOTROPIC_RUNS = {'field_x': ('x', 'y'), 'field_y': ('y', 'x')}   # run: (applied H axis, eddy current axis)
_ANISOTROPIC_TOLERANCE = 1e-4      # relative: measured <= 3e-6 (P2 on these cubes; the 1D losses differ >= 2.7x)


def _anisotropic_slab_runs():
    runs = {}
    for run, (field_axis, _) in _ANISOTROPIC_RUNS.items():
        spec = _slab_spec('quadratic', field_axis,
                          {f'sigma_dc_{axis}{axis}': value for axis, value in _ANISOTROPIC_SIGMA.items()})
        spec.title = f'3D eddy currents: anisotropic-sigma slab in a tangential H_{field_axis} (quadratic)'
        runs[run] = spec
    return runs


def _check_anisotropic_slab(results_by_name):
    checks = SubChecks()
    depths = {}
    for run, (_, current_axis) in _ANISOTROPIC_RUNS.items():
        loss, centre, depths[run] = _slab_expected(_ANISOTROPIC_SIGMA[current_axis])
        results = results_by_name[run]
        checks.add_relative(f'{run}_eddy_loss', _derived(results, _EDDY_LOSS_VALUE), loss, _ANISOTROPIC_TOLERANCE)
        checks.add_relative(f'{run}_centre_B', last_value(results, _MAGNETIC, 'centre_B'), centre,
                            _ANISOTROPIC_TOLERANCE)
    return checks.result(skin_depths=depths, sigma=_ANISOTROPIC_SIGMA,
                         losses_by_sigma={axis: _slab_expected(value)[0] for axis, value in _ANISOTROPIC_SIGMA.items()})


# ---- magnetic_ac_3d_displacement_slab ----
# The slab of _slab_spec made of a MnZn-ferrite-like lossy dielectric (omega eps0 eps_r / sigma ~ 1.1): gamma^2 =
# j omega mu (sigma + j omega eps0 eps_r), gamma ~ (246 + 642j) 1/m (without the displacement current (1 + j) 397
# 1/m). Option (a): the displacement current only where sigma_dc > 0, so the air layers stay quasi-static (H_x uniform
# there).
_DIELECTRIC_SIGMA = 10.0               # S/m
_DIELECTRIC_EPS = 1e5                  # eps_dc
_DIELECTRIC_MU = 2000.0                # mu_dc
_DIELECTRIC_FREQUENCY = 2e6            # Hz
_DIELECTRIC_TOLERANCE = 3e-2           # degree 1 on the 0.25 mm Kuhn cubes (|gamma| h ~ 0.17), as the linear slab
_ELECTRIC_ENERGY_VALUE = 'W_e'


def _dielectric_slab_spec():
    """_slab_spec('linear') with the ferrite slab, displacement_current on, f = _DIELECTRIC_FREQUENCY."""
    spec = _slab_spec('linear')
    spec.title = '3D eddy and displacement currents: lossy-dielectric slab in a tangential field (linear)'
    spec.materials = [MaterialSpec('ferrite', properties={'sigma_dc': _DIELECTRIC_SIGMA, 'eps_dc': _DIELECTRIC_EPS,
                                                          'mu_dc': _DIELECTRIC_MU}, selection=['slab'])]
    spec.physics[0].settings.update({'frequency': _DIELECTRIC_FREQUENCY, 'displacement_current': True})
    spec.derived_values.append(DerivedValueSpec(_ELECTRIC_ENERGY_VALUE, f'{_MAGNETIC}_electric_energy', [],
                                                GLOBAL_DERIVED_OPERATION))
    return {'linear': spec}


def _dielectric_slab_expected():
    """(eddy loss [W], electric energy [J], |B| at the slab centre [T], gamma) of the 1D phasor solution H_x = H0
    cosh(gamma (z - zc)) / cosh(gamma d / 2): the complex power into the slab per area H0^2 gamma tanh(gamma d / 2) /
    (sigma + j omega eps) = P + 2 j omega (W_m - W_e), its real part the loss; E is shared by both densities, so W_e =
    P eps / (2 sigma)."""
    omega = 2.0 * math.pi * _DIELECTRIC_FREQUENCY
    permittivity = EPS0 * _DIELECTRIC_EPS
    admittivity = _DIELECTRIC_SIGMA + 1j * omega * permittivity
    gamma = cmath.sqrt(1j * omega * MU0 * _DIELECTRIC_MU * admittivity)
    half = 0.5 * (_SLAB_RANGE[1] - _SLAB_RANGE[0])
    per_area = _SLAB_FIELD ** 2 * (gamma * cmath.tanh(gamma * half) / admittivity).real
    loss = per_area * _SLAB_SIZE[0] * _SLAB_SIZE[1]
    return (loss, loss * permittivity / (2.0 * _DIELECTRIC_SIGMA),
            MU0 * _DIELECTRIC_MU * _SLAB_FIELD / abs(cmath.cosh(gamma * half)), gamma)


def _check_dielectric_slab(results_by_name):
    loss, electric, centre, gamma = _dielectric_slab_expected()
    results = results_by_name['linear']
    checks = SubChecks()
    checks.add_relative('eddy_loss', _derived(results, _EDDY_LOSS_VALUE), loss, _DIELECTRIC_TOLERANCE)
    checks.add_relative('electric_energy', _derived(results, _ELECTRIC_ENERGY_VALUE), electric, _DIELECTRIC_TOLERANCE)
    checks.add_relative('centre_B', last_value(results, _MAGNETIC, 'centre_B'), centre, _DIELECTRIC_TOLERANCE)
    return checks.result(gamma_per_m=[gamma.real, gamma.imag])


# ---- magnetic_ac_3d_coil_inductance ----
_COIL_CELL = 4e-5                                   # m: the unit of the layout and the fine Kuhn cubes
# the boxes lie on even cells, so twice the cell still fits them: identities and runs compared on one mesh use it (the
# discretisation error drops out)
COARSE_COIL_CELL = 2.0 * _COIL_CELL
_COIL_CELLS = (12, 10, 10)
_COIL_BOXES = {'coil_outer': ((4, 2, 2), (8, 8, 8)), 'coil_inner': ((4, 4, 4), (8, 6, 6)),
               'core': ((2, 4, 4), (10, 6, 6))}
_COIL_PERMEABILITY = 50.0
_COIL_TURNS, _COIL_CURRENT = 50, 0.2                # -, A
_COIL_FREQUENCY = 1e3                               # Hz (no conductor: the field is the static one)
_IDENTITY_TOLERANCE = 1e-4                          # gauge regularisation 1e-6 x O(1) and float64 quadrature
_REFERENCE_TOLERANCE = 5e-2                         # A (edge) vs reduced scalar potential FEM on one P2 mesh
_BACKEND_TOLERANCE = 1e-8                           # double factors on both backends
_COIL_HALF_TOLERANCE = 1e-2                         # half vs full coil on equal cells: other tetrahedra
_FACTOR_TOLERANCE = 1e-12                           # the image factors
# The coil is symmetric about its midplane x = 6 cells: the half model keeps x >= 6 cells (shifted to 0), half the
# turns, symmetry on x_lo
_HALF_COIL_SHIFT = _COIL_CELLS[0] // 2


def _coil_spec(order, backend='cpu', type_name=MAGNETIC_AC_3D_TYPE_NAME, cell=COARSE_COIL_CELL, half=False):
    """Square coil around x with a mu_dc 50 core filling its hole and beyond its ends, every face insulation, on Kuhn
    cubes of `cell`; half: cut by its midplane normal to x."""
    shift = _HALF_COIL_SHIFT if half else 0
    geometry = []
    for name, (low, high) in _COIL_BOXES.items():
        low, high = (max(low[0] - shift, 0), *low[1:]), (high[0] - shift, *high[1:])
        geometry.append(_box(name, *(tuple(index * _COIL_CELL for index in corner) for corner in (low, high))))
    geometry.append(GeometrySpec('winding', 'difference', {'base': 'coil_outer', 'subtract': ['coil_inner']}))
    settings = {'discretization': order}
    if type_name == MAGNETIC_AC_3D_TYPE_NAME:
        settings['frequency'] = _COIL_FREQUENCY
    features = [FeatureSpec('coil', 'coil', ['winding'],
                            {'axis': 'x', 'turns': _COIL_TURNS // 2 if half else _COIL_TURNS,
                             'current': _COIL_CURRENT})]
    if half:
        features.append(FeatureSpec('midplane', 'symmetry', ['x_lo']))
    cells = (_COIL_CELLS[0] - shift, *_COIL_CELLS[1:])
    return _ac_spec(f"3D coil {'half model' if half else 'inductance'} on tetrahedra ({type_name}, {order}, {backend})",
                    tuple(count * _COIL_CELL for count in cells), features, cell,
                    materials=[MaterialSpec('core', properties={'mu_dc': _COIL_PERMEABILITY}, selection=['core'])],
                    geometry=geometry, settings=settings, backend=backend, type_name=type_name)


def _coil_runs():
    return {'quadratic': _coil_spec('quadratic'), 'linear': _coil_spec('linear'),
            'quadratic_gpu': _coil_spec('quadratic', 'gpu'), 'half': _coil_spec('quadratic', half=True),
            'half_fine': _coil_spec('quadratic', cell=_COIL_CELL, half=True),
            'reference': _coil_spec('quadratic', type_name='magnetostatics_3d', cell=_COIL_CELL),
            'reference_half': _coil_spec('quadratic', type_name='magnetostatics_3d', cell=_COIL_CELL, half=True)}


def _check_coil(results_by_name):
    """Energy identity W = L I^2 / 4 and R = 0 per AC run (the unfolded values of the half models), the half model
    against the full one on the coarse cells, the fine half model's inductance against magnetostatics_3d's, the gpu
    inductance against the cpu one (when the gpu run ran); magnetostatics_3d's half model (tetrahedra mirror-plane
    totals): W = L I^2 / 2 unfolded, inductance and energy against its full coil, mirror_factor 2."""
    checks = SubChecks()
    inductances = {}
    for run, results in results_by_name.items():
        coil = results.result(_MAGNETIC, 'coil')
        inductances[run] = float(coil['inductance'])
        if run.startswith('reference'):
            continue
        energy = float(coil['energy'])
        checks.add_error(f'{run}_energy_identity', abs(energy - 0.25 * inductances[run] * _COIL_CURRENT ** 2) / energy,
                         _IDENTITY_TOLERANCE)
        reactance = 2.0 * math.pi * _COIL_FREQUENCY * inductances[run]
        checks.add_error(f'{run}_resistance', abs(float(coil['resistance'])) / reactance, _BACKEND_TOLERANCE)
    full, half = (results_by_name[run].result(_MAGNETIC, 'coil') for run in ('quadratic', 'half'))
    for key in ('inductance', 'energy'):
        checks.add_relative(f'half_{key}', half[key], full[key], _COIL_HALF_TOLERANCE)
    checks.add_error('mirror_factor', abs(float(half['mirror_factor']) - 2.0), _FACTOR_TOLERANCE)
    full, half = (results_by_name[run].result(_MAGNETIC, 'coil') for run in ('reference', 'reference_half'))
    energy = float(half['energy'])
    checks.add_error('static_half_energy_identity',
                     abs(energy - 0.5 * float(half['inductance']) * _COIL_CURRENT ** 2) / energy, _IDENTITY_TOLERANCE)
    for key in ('inductance', 'energy'):
        checks.add_relative(f'static_half_{key}', half[key], full[key], _COIL_HALF_TOLERANCE)
    checks.add_error('static_mirror_factor', abs(float(half['mirror_factor']) - 2.0), _FACTOR_TOLERANCE)
    checks.add_error('quadratic_vs_magnetostatics_3d',
                     relative_error(inductances['half_fine'], inductances['reference']), _REFERENCE_TOLERANCE)
    if 'quadratic_gpu' in inductances:
        checks.add_error('gpu_vs_cpu', relative_error(inductances['quadratic_gpu'], inductances['quadratic']),
                         _BACKEND_TOLERANCE)
    return checks.result(inductances=inductances)


# ---- magnetic_ac_3d_coil_circuit ----
_CIRCUIT_SERIES = 1e-2                              # Ohm in series with the coil
_CIRCUIT_NETLIST = 'V1 a 0 AC 1\nR1 a b 10m\nX1 b 0 coil'
_CIRCUIT_TOLERANCE = 1e-8                           # Schur complement vs the direct current-driven solve


def _circuit_runs():
    """The linear coil current-driven (its impedance) and driven by a 1 V source through 10 mOhm."""
    driven = _coil_spec('linear')
    driven.physics[0].features[0].params.update({'drive': 'circuit'})
    driven.physics[0].features.append(FeatureSpec('circuit', 'external_circuit', [], {'netlist': _CIRCUIT_NETLIST}))
    return {'reference': _coil_spec('linear'), 'circuit': driven}


def _check_circuit(results_by_name):
    """I = 1 V / (R1 + Z_coil), Z_coil = R + j omega L of the current-driven run on the same mesh."""
    reference = results_by_name['reference'].result(_MAGNETIC, 'coil')
    omega = 2.0 * math.pi * _COIL_FREQUENCY
    impedance = complex(float(reference['resistance']), omega * float(reference['inductance']))
    expected = 1.0 / (_CIRCUIT_SERIES + impedance)
    coil = results_by_name['circuit'].result(_MAGNETIC, 'coil')
    current = complex(float(coil['current_re']), float(coil['current_im']))
    voltage = complex(float(coil['voltage_re']), float(coil['voltage_im']))
    checks = SubChecks()
    checks.add_error('coil_current', abs(current - expected) / abs(expected), _CIRCUIT_TOLERANCE,
                     measured=[current.real, current.imag], expected=[expected.real, expected.imag])
    checks.add_error('kvl', abs(voltage + _CIRCUIT_SERIES * current - 1.0), _CIRCUIT_TOLERANCE)
    return checks.result(coil_impedance=[impedance.real, impedance.imag])


# ---- magnetic_ac_3d_solid_conductor ----
# A copper busbar filling the window: current along x between the terminals x_lo (plus) / x_hi (minus), width W along y
# (perfect magnetic conductor sides: no y dependence), thickness d along z (insulation faces: A_x = 0, the isolated
# sheet): the 1D field J_x(z) = J0 cosh(k z) / cosh(k d / 2), Z = L k / (2 sigma W tanh(k d / 2)), k = (1 + j) / delta
BUS_CELL = 2.5e-4                      # m, Kuhn cubes
BUS_SIZE = (1e-3, 5e-4, 4e-3)          # m: length L (x), width W (y), thickness d (z): 4 x 2 x 16 cubes
BUS_SIGMA = 5.8e7                      # S/m
BUS_FREQUENCY = 1e3                    # Hz: skin depth 2.09 mm, d / delta = 1.9
_BUS_LOW_FREQUENCY = 1.0               # Hz: Re Z / R - 1 = Re(y / 3 - y^2 / 45 ...) ~ 7.5e-8 (y = j omega mu0 sigma d^2 / 4)
BUS_VOLTAGE, BUS_CURRENT = 1e-3, 10.0  # V, A (peak)
_BUS_MAGNETIC_LOSS = 0.5               # mu_dc_loss of the lossy run (mu_dc 1)
_BUS_DC_TOLERANCE = 1e-6               # uniform current: exact in the space; gauge x omega mu0 sigma d^2 terms ~ 1e-7
_BUS_DRIVE_TOLERANCE = 1e-8            # voltage vs current drive: one linear system, round-off of the bordered factor
_BUS_SKIN_TOLERANCE = 5e-3             # quadratic edge elements, 16 cells over d = 1.9 skin depths
_BUS_POYNTING_TOLERANCE = 1e-9         # Re(V I*) / 2 = int sigma |E|^2 / 2 + (omega / 2) int Im(nu) |B|^2 exactly
_BUS_CIRCUIT_SERIES = 1e-5             # Ohm
_BUS_CIRCUIT_NETLIST = 'V1 a 0 AC 1m\nR1 a b 10u\nX1 b 0 bus'
_BUS_CIRCUIT_TOLERANCE = 1e-8
_POWER_VALUE, _MAGNETIC_LOSS_VALUE = 'P_eddy', 'P_magnetic'


def bus_spec(drive, frequency=BUS_FREQUENCY, size=BUS_SIZE, faces=None, terminals=('x_lo', 'x_hi'),
             magnetic_loss=0.0, title=''):
    """The busbar (quadratic): solid_conductor 'bus' (box 'bus' filling the window of `size`) driven by BUS_VOLTAGE /
    BUS_CURRENT / a circuit between `terminals`, faces {feature type: [window sides]} (default:
    perfect_magnetic_conductor on the y sides), eddy_loss and magnetic_loss as derived values."""
    faces = {'perfect_magnetic_conductor': ['y_lo', 'y_hi']} if faces is None else faces
    features = [FeatureSpec(f'{kind}_faces', kind, list(sides)) for kind, sides in faces.items()]
    features.append(FeatureSpec('bus', 'solid_conductor', ['bus'],
                                {'plus_face': terminals[0], 'minus_face': terminals[1], 'drive': drive,
                                 'voltage': BUS_VOLTAGE, 'current': BUS_CURRENT, 'phase': 0.0}))
    properties = {'sigma_dc': BUS_SIGMA}
    if magnetic_loss:
        properties.update({'mu_dc': 1.0, 'mu_dc_loss': magnetic_loss})
    spec = _ac_spec(title or f'3D busbar ({drive} drive, {frequency:g} Hz)', size, features, BUS_CELL,
                    materials=[MaterialSpec('copper', properties=properties, selection=['bus'])],
                    geometry=[_box('bus', (0.0, 0.0, 0.0), size)],
                    settings={'discretization': 'quadratic', 'frequency': frequency})
    spec.derived_values = [DerivedValueSpec(_POWER_VALUE, f'{_MAGNETIC}_eddy_loss', [], GLOBAL_DERIVED_OPERATION),
                           DerivedValueSpec(_MAGNETIC_LOSS_VALUE, f'{_MAGNETIC}_magnetic_loss', [],
                                            GLOBAL_DERIVED_OPERATION)]
    return spec


def bus_impedance(frequency, size=BUS_SIZE) -> complex:
    """Z = L k / (2 sigma W tanh(k d / 2)) of the isolated sheet (the busbar's 1D solution)."""
    wavenumber = (1.0 + 1.0j) * math.sqrt(math.pi * frequency * MU0 * BUS_SIGMA)
    return size[0] * wavenumber / (2.0 * BUS_SIGMA * size[1] * cmath.tanh(0.5 * wavenumber * size[2]))


def complex_result(result, key) -> complex:
    return complex(float(result[f'{key}_re']), float(result[f'{key}_im']))


def result_impedance(result) -> complex:
    """V / I of a coil / conductor result."""
    return complex_result(result, 'voltage') / complex_result(result, 'current')


def _bus_runs():
    return {'dc': bus_spec('voltage', _BUS_LOW_FREQUENCY), 'voltage': bus_spec('voltage'),
            'current': bus_spec('current'), 'lossy': bus_spec('voltage', magnetic_loss=_BUS_MAGNETIC_LOSS),
            'circuit': _bus_circuit_spec()}


def _bus_circuit_spec():
    spec = bus_spec('circuit', title='3D busbar in an external circuit')
    spec.physics[0].features.append(FeatureSpec('circuit', 'external_circuit', [], {'netlist': _BUS_CIRCUIT_NETLIST}))
    return spec


def _check_bus(results_by_name):
    """DC resistance, voltage vs current drive, the skin-effect impedance, the Poynting identity (with and without
    mu_dc_loss), the circuit current."""
    checks = SubChecks()
    results = {run: item.result(_MAGNETIC, 'bus') for run, item in results_by_name.items()}
    resistance = BUS_SIZE[0] / (BUS_SIGMA * BUS_SIZE[1] * BUS_SIZE[2])
    checks.add_relative('dc_resistance', float(results['dc']['dc_resistance']), resistance, _BUS_DC_TOLERANCE)
    checks.add_relative('low_frequency_resistance', result_impedance(results['dc']).real,
                        bus_impedance(_BUS_LOW_FREQUENCY).real, _BUS_DC_TOLERANCE)
    by_voltage, by_current = result_impedance(results['voltage']), result_impedance(results['current'])
    checks.add_error('voltage_vs_current_drive', abs(by_voltage - by_current) / abs(by_current), _BUS_DRIVE_TOLERANCE)
    checks.add_error('current_held', abs(complex_result(results['current'], 'current') - BUS_CURRENT) / BUS_CURRENT,
                     _BUS_DRIVE_TOLERANCE)
    expected = bus_impedance(BUS_FREQUENCY)
    checks.add_error('skin_impedance', abs(by_current - expected) / abs(expected), _BUS_SKIN_TOLERANCE,
                     measured=[by_current.real, by_current.imag], expected=[expected.real, expected.imag])
    for run in ('voltage', 'current', 'lossy'):
        power = float(results[run]['power'])
        magnetic = _derived(results_by_name[run], _MAGNETIC_LOSS_VALUE)
        checks.add_error(f'{run}_poynting', abs(power - float(results[run]['loss']) - magnetic) / power,
                         _BUS_POYNTING_TOLERANCE)
        checks.add_error(f'{run}_loss_is_eddy_loss',
                         abs(float(results[run]['loss']) - _derived(results_by_name[run], _POWER_VALUE)) / power,
                         _BUS_POYNTING_TOLERANCE)
    # the lossy run must exercise the magnetic term: at least 1 % of its terminal power
    checks.add_bound('lossy_magnetic_share', _derived(results_by_name['lossy'], _MAGNETIC_LOSS_VALUE)
                     / float(results['lossy']['power']), 1e-2, at_least=True)
    source = 1e-3 / (_BUS_CIRCUIT_SERIES + by_current)
    current = complex_result(results['circuit'], 'current')
    checks.add_error('circuit_current', abs(current - source) / abs(source), _BUS_CIRCUIT_TOLERANCE,
                     measured=[current.real, current.imag], expected=[source.real, source.imag])
    return checks.result(resistance=resistance, impedance=[by_current.real, by_current.imag])


# ---- magnetic_ac_3d_litz_proximity ----
# A litz ring around z (no current) in a uniform applied B_z: every strand (along curl T, in the x-y plane) sees a
# transverse field; a / delta ~ 0.096, so the low-frequency proximity loss fill a^2 sigma omega^2 B^2 / 8 per winding
# volume holds to O((a / delta)^4); the near-vacuum winding leaves B uniform to O(fill (a / delta)^2) in quadrature
# (second order in the loss). The fill is the solver's own (the mean cross-section turns V / int |curl T| dV)
_LITZ_CELL = 1e-3                      # m, Kuhn cubes
_LITZ_CELLS = (10, 10, 4)
_LITZ_OUTER = ((1, 1, 1), (9, 9, 3))   # cells: the ring between these boxes, 2 cells thick and high
_LITZ_INNER = ((3, 3, 1), (7, 7, 3))
_LITZ_SIGMA = 5.8e7                    # S/m
_LITZ_FREQUENCY = 4e3                  # Hz: skin depth 1.04 mm
_LITZ_TURNS, _LITZ_STRANDS, _LITZ_DIAMETER = 8, 8, 0.2e-3   # fill ~ 0.5 of the 4 mm^2 section
_LITZ_FIELD = 1e-2                     # T, applied B_z
_LITZ_TOLERANCE = 1e-2                 # the series O((a / delta)^4) and the strand directions of the ring corners
_MAGNETIC_LOSS_VALUE = 'P_magnetic'


def _litz_ring_spec():
    geometry = [_box(name, *(tuple(index * _LITZ_CELL for index in corner) for corner in corners))
                for name, corners in (('ring_outer', _LITZ_OUTER), ('ring_inner', _LITZ_INNER))]
    geometry.append(GeometrySpec('ring', 'difference', {'base': 'ring_outer', 'subtract': ['ring_inner']}))
    spec = _ac_spec(
        '3D litz ring in a uniform field: proximity loss (magnetic_fields_ac_3d)',
        tuple(count * _LITZ_CELL for count in _LITZ_CELLS),
        [FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': 0.0, 'B_z': _LITZ_FIELD}),
         FeatureSpec('ring', 'coil', ['ring'], {'axis': 'z', 'turns': _LITZ_TURNS, 'current': 0.0, 'winding': 'litz',
                                                'strands': _LITZ_STRANDS, 'strand_diameter': _LITZ_DIAMETER})],
        _LITZ_CELL, materials=[MaterialSpec('copper', properties={'sigma_dc': _LITZ_SIGMA}, selection=['ring'])],
        geometry=geometry, settings={'frequency': _LITZ_FREQUENCY, 'discretization': 'linear'})
    spec.derived_values = [DerivedValueSpec(_MAGNETIC_LOSS_VALUE, f'{_MAGNETIC}_magnetic_loss', [],
                                            GLOBAL_DERIVED_OPERATION)]
    return {'ring': spec}


def _check_litz_ring(results_by_name):
    results = results_by_name['ring']
    fill = float(results.result(_MAGNETIC, 'ring')['fill_factor'])
    omega = 2.0 * math.pi * _LITZ_FREQUENCY
    volume = _LITZ_CELL ** 3 * (math.prod(high - low for low, high in zip(*_LITZ_OUTER))
                                - math.prod(high - low for low, high in zip(*_LITZ_INNER)))
    radius = 0.5 * _LITZ_DIAMETER
    expected = fill * radius ** 2 * _LITZ_SIGMA * omega ** 2 * _LITZ_FIELD ** 2 / 8.0 * volume
    checks = SubChecks()
    checks.add_relative('proximity_loss', _derived(results, _MAGNETIC_LOSS_VALUE), expected, _LITZ_TOLERANCE)
    return checks.result(fill=fill, a_over_delta=radius / math.sqrt(2.0 / (omega * MU0 * _LITZ_SIGMA)))


# ---- magnetic_ac_3d_moving_slab ----
# A copper belt filling the window slides along x at v past an alternating H_z = H0 on its face x = 0 (H_t = 0 at
# x = L): A = A_y(x), J_y = sigma (-j omega A - v A'), so -nu A'' + sigma v A' + j omega sigma A = 0, nu A'(0) = H0,
# A'(L) = 0: exponents mu sigma v / 2 +- sqrt((mu sigma v / 2)^2 + j omega mu sigma). The mean force per area is the
# magnetic pressure mu0 H0^2 / 4 at any speed; power through the face Re(E H*) / 2 = loss + v x force.
_BELT_NAME = 'belt'
_BELT_CELL = 2.5e-4                    # m, Kuhn cubes: element Peclet number 0.32
_BELT_SIZE = (4e-3, 5e-4, 5e-4)        # m: 16 x 2 x 2 cubes
_BELT_SPEED = 20.0                     # m/s: mu sigma v / 2 = 729 1/m beside 1 / delta = 479 1/m
_BELT_FREQUENCY = 1e3                  # Hz
_BELT_FIELD = 1e3                      # A/m
_BELT_TOLERANCE = 1e-2


def _belt_spec():
    centre = {axis: 0.5 * size for axis, size in zip('xyz', _BELT_SIZE)}
    return {_BELT_NAME: _ac_spec(
        '3D eddy currents: copper belt sliding through an alternating field', _BELT_SIZE,
        [FeatureSpec('free', 'perfect_magnetic_conductor', ['x_hi', 'z_lo', 'z_hi']),
         FeatureSpec('walls', 'magnetic_insulation', ['y_lo', 'y_hi']),
         FeatureSpec('applied', 'magnetic_field', ['x_lo'], {'H_x': 0.0, 'H_y': 0.0, 'H_z': _BELT_FIELD}),
         FeatureSpec(_BELT_NAME, 'moving_conductor', ['copper_box'], {'velocity_x': _BELT_SPEED}),
         FeatureSpec('centre_J', 'probe', ['centre_point'], {'component': 'J_abs'})],
        _BELT_CELL, materials=[MaterialSpec('copper', properties={'sigma_dc': _SLAB_SIGMA},
                                            selection=['copper_box'])],
        geometry=[_box('copper_box', (0.0, 0.0, 0.0), _BELT_SIZE), GeometrySpec('centre_point', 'point', centre)],
        settings={'frequency': _BELT_FREQUENCY, 'discretization': 'quadratic'})}


def _belt_expected():
    """(loss [W], force_x [N], |J| at x = L / 2 [A/m^2]) of the 1D solution over the window cross-section."""
    omega, length = 2.0 * math.pi * _BELT_FREQUENCY, _BELT_SIZE[0]
    drift = 0.5 * MU0 * _SLAB_SIGMA * _BELT_SPEED
    root = cmath.sqrt(drift ** 2 + 1j * omega * MU0 * _SLAB_SIGMA)
    grow, decay = drift + root, drift - root
    # B = slope e^(decay x) + back e^(grow (x - L)): mu0 H0 at x = 0, 0 at x = L
    slope = MU0 * _BELT_FIELD / (1.0 - cmath.exp((decay - grow) * length))
    back = -slope * cmath.exp(decay * length)

    def potential_and_flux(x):
        first, second = slope * cmath.exp(decay * x), back * cmath.exp(grow * (x - length))
        return first / decay + second / grow, first + second

    area = _BELT_SIZE[1] * _BELT_SIZE[2]
    force = 0.25 * MU0 * _BELT_FIELD ** 2 * area
    given = 0.5 * (-1j * omega * potential_and_flux(0.0)[0] * _BELT_FIELD).real * area
    potential, flux = potential_and_flux(0.5 * length)
    return (given - _BELT_SPEED * force, force,
            _SLAB_SIGMA * abs(-1j * omega * potential - _BELT_SPEED * flux))


def _check_belt(results_by_name):
    results = results_by_name[_BELT_NAME]
    loss, force, current = _belt_expected()
    table = results.result(_MAGNETIC, _BELT_NAME)
    checks = SubChecks()
    for name, value, expected in (('loss', table['loss'], loss), ('force_x', table['force_x'], force),
                                  ('power', table['power'], _BELT_SPEED * force),
                                  ('centre_J', last_value(results, _MAGNETIC, 'centre_J'), current)):
        checks.add_relative(name, float(value), expected, _BELT_TOLERANCE)
    return checks.result(peclet=float(table['peclet']))


# ---- magnetic_ac_3d_periodic_quarter ----
# a quarter [0, L]^2 x [0, H] of a Kuhn box tied by the 90 deg turn about its z edge, on nodes renumbered at random
# (tied faces then meet in every node order, so that the degree-2 face ties hold 2 x 2 blocks), vs its four copies
_QUARTER_CELL, _QUARTER_CELLS = 4e-3, (3, 2)   # m; cubes along x / y and along z
_QUARTER_SIGMA, _QUARTER_FREQUENCY = 5.8e7, 500.0   # S/m, Hz: skin depth 3 mm
_QUARTER_MU = 20.0                       # of an iron cube off the axis
_QUARTER_FIELD = 1e3                     # A/m, H_z on the outer side faces
_QUARTER_SHEET = 0.2e-3                  # m, copper sheet between the two layers of cubes
_QUARTER_GAUGE = 1e-6                    # gauge_regularization of the full box
_QUARTER_TOLERANCE = 1e-7   # relative: two direct solves of one discrete problem (gauge conditioning; uncalibrated)


def _quarter_model(mesh, copies, condition, gauge):
    """The solved box (copies 4, no condition) or its quarter (1, tied by `condition`), quadratic elements."""
    import numpy as np
    from ...fem.domain3d import TetrahedronDomain
    from .selftests_periodic_symmetry import _assign
    from .solver_ac_fem3d import MagneticACFEMPhysics3D
    cell = _QUARTER_CELL
    # every region is symmetric under the quarter turns or a cube repeated by them: read in the first quarter's frame
    x, y, z = mesh.centroids().reshape(copies, -1, 3)[0].T
    conductor = (x < 2 * cell) & (y < 2 * cell) & (z < cell)
    iron = (x > 2 * cell) & (y > cell) & (y < 2 * cell) & (z < cell)
    arrays = {f'mu_dc_{axis}{axis}': np.where(iron, _QUARTER_MU, 1.0) for axis in 'xyz'}
    arrays.update({f'sigma_dc_{axis}{axis}': np.where(conductor, _QUARTER_SIGMA, 0.0) for axis in 'xyz'})
    domain = TetrahedronDomain(mesh, backend='cpu')
    physics = MagneticACFEMPhysics3D(domain, _QUARTER_FREQUENCY, gauge_regularization=gauge)
    _assign(domain, {name: np.tile(values, copies).astype(np.float32) for name, values in arrays.items()})
    sides = ('x_hi', 'y_hi')
    if condition is not None:
        physics.add_periodic_condition(condition)
    else:
        sides = ('x_lo', 'y_lo', *sides)
    for side in sides:
        physics.set_boundary(physics._side_faces[side], 'magnetic_field', (0.0, 0.0, _QUARTER_FIELD))
    physics.set_boundary(physics._side_faces['z_hi'], 'perfect_magnetic_conductor')
    corners = mesh.points[mesh.faces]                          # the sheet: z = cell, cell < |x|, |y| < 2 cell
    centre = np.abs(corners.mean(axis=1))
    sheet = ((np.abs(corners[..., 2] - cell) < 1e-6 * cell).all(axis=1)
             & (centre[:, :2] > cell).all(axis=1) & (centre[:, :2] < 2 * cell).all(axis=1))
    physics.add_thin_layer('sheet', (), _QUARTER_SHEET, _QUARTER_SIGMA, interior_faces=np.flatnonzero(sheet))
    physics.finalize()
    physics.step()
    return physics


def _check_periodic_quarter(_):
    """Quadratic elements: the tied quarter against the full box, B and J phasors per element turned by the copy's map,
    energy, eddy loss and sheet loss (x 4)."""
    import numpy as np
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh
    from ...fem.periodic_constraints import SymmetryMap
    from ...fem.selftests_periodic_constraints import renumbered_mesh
    from .periodic import periodic_condition
    from .selftests_periodic_symmetry import _error, _merged
    count, layers = _QUARTER_CELLS
    side, height = count * _QUARTER_CELL, layers * _QUARTER_CELL
    edges = np.linspace(0.0, side, count + 1)
    drawn = structured_box_mesh(edges, edges, np.linspace(0.0, height, layers + 1))
    turn = SymmetryMap('rotation', angle=0.5 * math.pi, centre=(0.0, 0.0, 0.0), axis=2)
    maps = [None] + [turn.power(index) for index in range(1, 4)]
    points, tets = _merged(drawn.points, drawn.tets.astype(np.int64), maps, _QUARTER_CELL)
    full_mesh = renumbered_mesh(build_tetrahedron_mesh(points, tets, window=(-side, -side, 0.0, side, side, height)), 3)
    mesh = renumbered_mesh(drawn, 7)
    condition = periodic_condition('quarter', ['x_lo'], {
        'source_face': 'y_lo', 'periodicity': 'periodic', 'transform': 'rotation', 'sector_angle': 90.0, 'axis': 'z'},
        mesh.window)
    # the gauge term is gauge nu0 / (window diagonal)^2: scaled, so that both hold the same one
    gauge = _QUARTER_GAUGE * (2.0 * side ** 2 + height ** 2) / (8.0 * side ** 2 + height ** 2)
    quarter = _quarter_model(mesh, 1, condition, gauge)
    full = _quarter_model(full_mesh, 4, None, _QUARTER_GAUGE)

    def phasors(physics, field):
        values = physics._element_values
        return np.stack([values[f'{field}_{axis}_re'] + 1j * values[f'{field}_{axis}_im'] for axis in 'xyz'], axis=1)

    def turned(vectors, symmetry):   # SymmetryMap.vectors is real
        return vectors if symmetry is None else symmetry.vectors(vectors.real) + 1j * symmetry.vectors(vectors.imag)

    checks = SubChecks()
    checks.add('sector_factor', quarter.window_mirror_factor == 4.0, quarter.window_mirror_factor)
    second = quarter._reduction.second
    pairs = 0 if second is None else int(second[0].size)
    checks.add('two_term_ties', pairs > 0, pairs)
    copies = quarter._sheet_split.n_copies
    checks.add('sheet_split', copies > 0 and full._sheet_split.n_copies == 4 * copies, copies)
    for field in 'BJ':
        expected = np.concatenate([turned(phasors(quarter, field), symmetry) for symmetry in maps])
        checks.add_error(f'{field}_elements', _error(phasors(full, field), expected), _QUARTER_TOLERANCE)
    quarter_scalars, full_scalars = quarter.scalars(), full.scalars()
    for name in ('energy', 'eddy_loss', 'sheet_loss'):
        checks.add_relative(name, quarter_scalars[name], full_scalars[name], _QUARTER_TOLERANCE)
        checks.add(f'{name}_positive', full_scalars[name] > 0.0, full_scalars[name])
    return checks.result(elements=[int(mesh.n_elements), int(full_mesh.n_elements)])


# ---- magnetic_ac_3d_bem_exterior ----
# A cube of edge 2 a in a uniform B0 along z in open space, one eighth drawn and no air at all: the exterior lies on the
# cube's own faces, x_lo and y_lo insulation planes, z_lo a symmetry plane (image planes of both signs; only z_lo is a
# model mirror plane, so the totals are those of a quarter cube).
# Permeable: to first order in chi = mu_r - 1 the magnetisation is uniform, and by the cubic symmetry its demagnetising
# factor at the centre is exactly 1/3, as for a sphere: B = 3 mu_r / (mu_r + 2) B0 up to O(chi^2) x the difference of
# the two shapes (< ~5e-4 at chi = 0.1). A closed window (B0 through it) would read B0, 6 % less.
# Conducting (a / delta = 0.06, its own field negligible): J_z = 0, the current circles in square sections, J = rot psi
# with -laplace psi = -j omega sigma B0, psi = 0 on the sides: P = sigma omega^2 B0^2 K / 8 per height, K = 0.1405770
# (2 a)^4 the torsion constant of a square. It needs J_n = 0 on the exterior faces and B0 inside from the loads alone.
# The coil of _coil_spec in open space: Im(V I*) / 2 = 2 omega W holds only with the energy outside the window.
_OPEN_CELL = 1e-4                                   # m, Kuhn cubes
_OPEN_CELLS = 4                                     # a / cell: 384 tetrahedra
_OPEN_FIELD = 1e-3                                  # T, B0
_OPEN_FREQUENCY = 100.0                             # Hz
_OPEN_PERMEABILITY = 1.1
_OPEN_SIGMA = 5.8e7                                 # S/m
_SQUARE_TORSION = 0.1405770                         # torsion constant / edge^4 of a square
_OPEN_PROBE = 1e-2 * _OPEN_CELL                     # m, off the centre (the window corner) along x, y and z
# of B0: 5 % / 20 % of the demagnetisation (0.064 B0) in the permeable runs; relative loss (uncalibrated)
_OPEN_TOLERANCES = {'permeable': 3e-3, 'permeable_linear': 1.3e-2, 'conducting': 1e-2}


def _open_cube_spec(order, properties):
    edge = _OPEN_CELLS * _OPEN_CELL
    spec = _ac_spec(
        f'3D eighth of a cube in a uniform alternating field in open space (BEM exterior on its faces, {order})',
        (edge,) * 3,
        [FeatureSpec('walls', 'magnetic_insulation', ['x_lo', 'y_lo']), FeatureSpec('mirror', 'symmetry', ['z_lo']),
         FeatureSpec('open', 'bem_exterior', []),
         FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': 0.0, 'B_z': _OPEN_FIELD}),
         FeatureSpec('centre_B', 'probe', ['centre_point'], {'component': 'B_abs'})],
        _OPEN_CELL, materials=[MaterialSpec('cube', properties=properties, selection=['all'])],
        geometry=[GeometrySpec('centre_point', 'point', dict.fromkeys('xyz', _OPEN_PROBE))],
        settings={'frequency': _OPEN_FREQUENCY, 'discretization': order})
    spec.derived_values = [DerivedValueSpec(_EDDY_LOSS_VALUE, f'{_MAGNETIC}_eddy_loss', [], GLOBAL_DERIVED_OPERATION)]
    return spec


def _open_runs():
    coil = _coil_spec('linear')
    coil.title = '3D coil in open space (BEM exterior on every window face, linear)'
    coil.physics[0].features.append(FeatureSpec('open', 'bem_exterior', []))
    iron = {'mu_dc': _OPEN_PERMEABILITY}
    return {'permeable': _open_cube_spec('quadratic', iron), 'permeable_linear': _open_cube_spec('linear', iron),
            'conducting': _open_cube_spec('quadratic', {'sigma_dc': _OPEN_SIGMA}), 'coil': coil}


def _check_open(results_by_name):
    checks = SubChecks()
    centre = 3.0 * _OPEN_PERMEABILITY / (_OPEN_PERMEABILITY + 2.0) * _OPEN_FIELD
    for run in ('permeable', 'permeable_linear'):
        checks.add_relative(f'{run}_centre_B', last_value(results_by_name[run], _MAGNETIC, 'centre_B'), centre,
                            _OPEN_TOLERANCES[run])
    edge = 2.0 * _OPEN_CELLS * _OPEN_CELL
    omega = 2.0 * math.pi * _OPEN_FREQUENCY
    cube_loss = _OPEN_SIGMA * (omega * _OPEN_FIELD) ** 2 * _SQUARE_TORSION * edge ** 4 / 8.0 * edge
    checks.add_relative('conducting_loss', _derived(results_by_name['conducting'], _EDDY_LOSS_VALUE), 0.25 * cube_loss,
                        _OPEN_TOLERANCES['conducting'])   # the drawn eighth and its z image
    coil = results_by_name['coil'].result(_MAGNETIC, 'coil')
    checks.add_relative('coil_energy_identity', coil['energy'], 0.25 * float(coil['inductance']) * _COIL_CURRENT ** 2,
                        _IDENTITY_TOLERANCE)
    return checks.result(expected_centre_B=centre)


AC_FEM_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_ac_3d_coil_circuit',
        label='Magnetic fields AC 3D: coil driven by an external circuit',
        description=('The magnetic_ac_3d_coil_inductance coil (linear edge elements, '
                     f'{COARSE_COIL_CELL * 1e6:g} um Kuhn cubes) with drive circuit in an '
                     f"external_circuit netlist '{_CIRCUIT_NETLIST.replace(chr(10), '; ')}': its current against 1 V "
                     '/ (R1 + Z_coil), Z_coil = R + j omega L of the same coil current-driven on the same mesh, and '
                     f'KVL V_coil + R1 I = 1 V; tolerance {_CIRCUIT_TOLERANCE:g} (the Schur complement of the field '
                     'factor is exact).'),
        specs=_circuit_runs, check=_check_circuit),
    SelfTestCase(
        name='magnetic_ac_3d_solid_conductor',
        label='Magnetic fields AC 3D: solid conductor (busbar) impedance, skin effect and power',
        description=(f'A copper busbar (sigma_dc {BUS_SIGMA:g} S/m) filling a {BUS_SIZE[0] * 1e3:g} x '
                     f'{BUS_SIZE[1] * 1e3:g} x {BUS_SIZE[2] * 1e3:g} mm window on Kuhn tetrahedra of '
                     f'{BUS_CELL * 1e3:g} mm, quadratic: terminals x_lo (plus) / x_hi (minus), perfect magnetic '
                     'conductor on the y sides, insulation on the z faces (the 1D sheet: Z = L k / (2 sigma W tanh(k d '
                     '/ 2)), k = (1 + j) / delta). DC resistance 1 / G_c and Re Z at '
                     f'{_BUS_LOW_FREQUENCY:g} Hz against L / (sigma W d) and the closed form ({_BUS_DC_TOLERANCE:g}); '
                     f'at {BUS_FREQUENCY:g} Hz the voltage-driven ({BUS_VOLTAGE:g} V) against the current-driven '
                     f'({BUS_CURRENT:g} A) impedance ({_BUS_DRIVE_TOLERANCE:g}), the skin-effect Z against the closed '
                     f'form ({_BUS_SKIN_TOLERANCE:g}), Re(V I*) / 2 = conductor loss + magnetic_loss (also with '
                     f'mu_dc_loss {_BUS_MAGNETIC_LOSS:g}) and conductor loss = eddy_loss ({_BUS_POYNTING_TOLERANCE:g}); '
                     f"the bar in the external_circuit '{_BUS_CIRCUIT_NETLIST.replace(chr(10), '; ')}' against 1 mV / "
                     f'(R1 + Z) ({_BUS_CIRCUIT_TOLERANCE:g}).'),
        specs=_bus_runs, check=_check_bus),
    SelfTestCase(
        name='magnetic_ac_3d_slab_skin_effect',
        label='Magnetic fields AC 3D: skin effect in a conducting slab',
        description=(f'magnetic_fields_ac_3d on Kuhn tetrahedra of {_SLAB_CELL * 1e3:g} mm: a copper slab (sigma_dc '
                     f'{_SLAB_SIGMA:g} S/m, {(_SLAB_RANGE[1] - _SLAB_RANGE[0]) * 1e3:g} mm thick along z) in a '
                     f'{_SLAB_SIZE[0] * 1e3:g} x {_SLAB_SIZE[1] * 1e3:g} x {_SLAB_SIZE[2] * 1e3:g} mm box at '
                     f'{_SLAB_FREQUENCY:g} Hz (skin depth 2.09 mm); magnetic_field H_x = {_SLAB_FIELD:g} A/m on '
                     'z_lo / z_hi, perfect magnetic conductor on the x faces, insulation on the y faces: the 1D '
                     'solution H_x = H0 cosh(k (z - zc)) / cosh(k d / 2), k = (1 + j) / delta. eddy_loss against '
                     'H0^2 Re(k tanh(k d / 2)) / sigma x the cross-section and the B_abs probe at the slab centre '
                     'against mu0 H0 / |cosh(k d / 2)|; relative tolerances '
                     f"{_SLAB_TOLERANCES['quadratic']:g} (quadratic) and {_SLAB_TOLERANCES['linear']:g} (linear)."),
        specs=lambda: {order: _slab_spec(order) for order in _SLAB_TOLERANCES}, check=_check_slab),
    SelfTestCase(
        name='magnetic_ac_3d_anisotropic_slab',
        label='Magnetic fields AC 3D: skin effect in a slab of anisotropic conductivity',
        description=('The magnetic_ac_3d_slab_skin_effect layout (quadratic) with sigma_dc_xx '
                     f"{_ANISOTROPIC_SIGMA['x']:g}, sigma_dc_yy {_ANISOTROPIC_SIGMA['y']:g}, sigma_dc_zz "
                     f"{_ANISOTROPIC_SIGMA['z']:g} S/m (skin depths 4.18, 2.09, 8.36 mm) in the slab. field_x: H_x on "
                     'z_lo / z_hi, perfect magnetic conductor on the x faces, insulation on the y faces (eddy current '
                     'along y); field_y: H_y, the x and y faces swapped (eddy current along x). J_z = 0 in both, so '
                     'each run is the 1D phasor solution of the one component along its current: eddy_loss against '
                     'H0^2 Re(k tanh(k d / 2)) / sigma x the cross-section and the B_abs probe at the slab centre '
                     'against mu0 H0 / |cosh(k d / 2)|, k = (1 + j) / delta(sigma_yy) resp. delta(sigma_xx); relative '
                     f'tolerance {_ANISOTROPIC_TOLERANCE:g} (measured <= 3e-6). The three 1D losses differ by >= '
                     '2.7x, so any permutation of the tensor components (or one component read for all) fails the '
                     'loss of at least one run by far.'),
        specs=_anisotropic_slab_runs, check=_check_anisotropic_slab),
    SelfTestCase(
        name='magnetic_ac_3d_displacement_slab',
        label='Magnetic fields AC 3D: displacement current in a lossy-dielectric slab',
        description=('magnetic_fields_ac_3d, displacement_current on, degree 1 (linear) on the mesh and layout of '
                     f'magnetic_ac_3d_slab_skin_effect with a ferrite slab (sigma_dc {_DIELECTRIC_SIGMA:g} S/m, eps_dc '
                     f'{_DIELECTRIC_EPS:g}, mu_dc {_DIELECTRIC_MU:g}) at {_DIELECTRIC_FREQUENCY:g} Hz (omega eps / '
                     'sigma ~ 1.1; the displacement current only where sigma_dc > 0, the air layers quasi-static). '
                     'The 1D solution H_x = H0 cosh(gamma (z - zc)) / cosh(gamma d / 2), gamma^2 = j omega mu (sigma + '
                     'j omega eps0 eps_r): eddy_loss against H0^2 Re(gamma tanh(gamma d / 2) / (sigma + j omega eps)) '
                     'x the cross-section, electric_energy against eddy_loss eps / (2 sigma), the B_abs probe at the '
                     'slab centre against mu H0 / |cosh(gamma d / 2)|; relative tolerance '
                     f'{_DIELECTRIC_TOLERANCE:g} each.'),
        specs=_dielectric_slab_spec, check=_check_dielectric_slab),
    SelfTestCase(
        name='magnetic_ac_3d_coil_inductance',
        label='Magnetic fields AC 3D: coil inductance and energy identity',
        description=(f'A square coil around x ({_COIL_TURNS} turns x {_COIL_CURRENT:g} A at {_COIL_FREQUENCY:g} Hz) '
                     f'with a mu_dc {_COIL_PERMEABILITY:g} core, no conductor, every face insulation, on Kuhn '
                     f'tetrahedra of {COARSE_COIL_CELL * 1e6:g} um, quadratic and linear edge elements: the '
                     'time-averaged energy (1/4) Re(a^H K a) equals L '
                     'I^2 / 4 of the coil inductance Im(Z) / omega (the coil load is orthogonal to gradients, so the '
                     f'gauge term only enters at the regularisation level; tolerance {_IDENTITY_TOLERANCE:g}) and R = '
                     '0 (no sigma_dc); the quadratic run on the gpu backend (Automatic: cuDSS with '
                     f'nvmath-python) against the cpu one, tolerance {_BACKEND_TOLERANCE:g} (skipped without a GPU). '
                     f'Its half x >= midplane with {_COIL_TURNS // 2} turns and symmetry on the cut (x_lo): the '
                     f'unfolded inductance and energy against the full coil ({_COIL_HALF_TOLERANCE:g}: other '
                     'tetrahedra), the same identity, mirror_factor 2. The half on '
                     f'{_COIL_CELL * 1e6:g} um cubes: the unfolded inductance against the full coil in '
                     'magnetostatics_3d (reduced scalar potential, quadratic) on the same cubes, tolerance '
                     f'{_REFERENCE_TOLERANCE:g} (the two discretisations bracket the true value). The same half '
                     'in magnetostatics_3d (tetrahedra mirror-plane totals): unfolded energy = L I^2 / 2, inductance '
                     f'and energy against its full coil ({_COIL_HALF_TOLERANCE:g}), mirror_factor 2.'),
        specs=_coil_runs, check=_check_coil, backends=('cpu', 'gpu')),
    SelfTestCase(
        name='magnetic_ac_3d_litz_proximity',
        label='Magnetic fields AC 3D: litz winding proximity loss in a uniform field',
        description=(f'A square litz ring around z ({_LITZ_TURNS} turns x {_LITZ_STRANDS} strands of '
                     f'{_LITZ_DIAMETER * 1e3:g} mm, copper sigma_dc {_LITZ_SIGMA:g} S/m, no current; 2 x 2 cells '
                     f'section) in a {_LITZ_CELLS[0]} x {_LITZ_CELLS[1]} x {_LITZ_CELLS[2]} box of '
                     f'{_LITZ_CELL * 1e3:g} mm Kuhn cubes, linear edge elements, external_field B_z = '
                     f'{_LITZ_FIELD:g} T at {_LITZ_FREQUENCY:g} Hz (a / delta ~ 0.096): every strand lies across the '
                     'field, so '
                     'magnetic_loss equals the low-frequency proximity loss fill a^2 sigma omega^2 B^2 / 8 x the '
                     'winding volume (fill the solver\'s, read from the coil result); relative tolerance '
                     f'{_LITZ_TOLERANCE:g} (the O((a / delta)^4) series and the corner strand directions).'),
        specs=_litz_ring_spec, check=_check_litz_ring),
    SelfTestCase(
        name='magnetic_ac_3d_moving_slab',
        label='Magnetic fields AC 3D: conductor sliding through an alternating field',
        description=(f'A copper belt (sigma_dc {_SLAB_SIGMA:g} S/m) filling a {_BELT_SIZE[0] * 1e3:g} x '
                     f'{_BELT_SIZE[1] * 1e3:g} x {_BELT_SIZE[2] * 1e3:g} mm window on {_BELT_CELL * 1e3:g} mm Kuhn '
                     f'cubes (quadratic), moving_conductor along x at {_BELT_SPEED:g} m/s, magnetic_field H_z = '
                     f'{_BELT_FIELD:g} A/m at {_BELT_FREQUENCY:g} Hz on x_lo, natural x_hi: the 1D convection-'
                     "diffusion phasor -nu A'' + sigma v A' + j omega sigma A = 0. Result loss (power through the face "
                     '- v x force), force_x (mu0 H0^2 / 4 x the cross-section), power (v x force) and the |J| probe '
                     f'at the centre (sigma |-j omega A - v B|); relative tolerance {_BELT_TOLERANCE:g}.'),
        specs=_belt_spec, check=_check_belt),
    SelfTestCase(
        name='magnetic_ac_3d_bem_exterior',
        label='Magnetic fields AC 3D: open space by a BEM exterior',
        description=(f'An eighth ({_OPEN_CELLS} x {_OPEN_CELLS} x {_OPEN_CELLS} Kuhn cubes of {_OPEN_CELL * 1e3:g} mm) '
                     f'of a cube in B_z = {_OPEN_FIELD:g} T at {_OPEN_FREQUENCY:g} Hz with bem_exterior on the cube\'s '
                     'own faces (no air drawn), insulation on x_lo / y_lo, symmetry on z_lo. mu_dc '
                     f'{_OPEN_PERMEABILITY:g}: B at the centre against 3 mu / (mu + 2) B0 (demagnetising factor 1/3 by '
                     f"the cubic symmetry), quadratic ({_OPEN_TOLERANCES['permeable']:g}) and linear "
                     f"({_OPEN_TOLERANCES['permeable_linear']:g}); sigma_dc {_OPEN_SIGMA:g} S/m: eddy_loss against "
                     'sigma omega^2 B0^2 K / 8 per height, K = 0.1406 edge^4 '
                     f"({_OPEN_TOLERANCES['conducting']:g}). The magnetic_ac_3d_coil_inductance coil (linear) with "
                     'every window face open: energy = L I^2 / 4 with the energy outside '
                     f'({_IDENTITY_TOLERANCE:g}). Tolerances of the cube uncalibrated.'),
        specs=_open_runs, check=_check_open),
    SelfTestCase(
        name='magnetic_ac_3d_periodic_quarter',
        label='Magnetic fields AC 3D: quadratic elements on a sector vs the full box',
        description=(f'CPU, scripted: a quarter ({_QUARTER_CELLS[0]} x {_QUARTER_CELLS[0]} x {_QUARTER_CELLS[1]} Kuhn '
                     f'cubes of {_QUARTER_CELL * 1e3:g} mm, nodes numbered at random, quadratic edge elements) with '
                     'periodic_condition 90 deg about z against the full box of its four copies: a conducting block '
                     f'across the cuts (sigma_dc {_QUARTER_SIGMA:g} S/m), an iron cube and a thin_layer inside the '
                     f'window off the cuts, H_z on the outer sides at {_QUARTER_FREQUENCY:g} Hz. The B and J phasors '
                     'per element (turned), energy, eddy_loss and the sheet loss (x 4) agree within '
                     f'{_QUARTER_TOLERANCE:g} (one discrete problem, two direct solves); some face ties hold two '
                     'terms.'),
        specs=lambda: {}, check=_check_periodic_quarter, max_wall_time=120.0),
)
