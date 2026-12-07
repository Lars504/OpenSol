"""Self-tests of magnetic_fields_ac_3d (MagneticACFEMPhysics3D on builtin Kuhn tetrahedra): the skin effect of a
conducting slab in a tangential applied field against the 1D phasor solution, and a coil around a permeable core (no
conductor): the energy identity W = L I^2 / 4, the inductance against magnetostatics_3d on the same mesh and the cpu
vs gpu backends. Specs built fresh; registered by definition_ac3d."""
import cmath
import math

from ...core.constants import MU0, TETRAHEDRON_MESH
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


def _slab_spec(order):
    """Copper slab between two air layers, H_x applied on z_lo / z_hi, PMC on the x faces, insulation on the y faces:
    the 1D field A_y(z) of an infinite slab in a uniform tangential field."""
    centre = (0.5 * _SLAB_SIZE[0], 0.5 * _SLAB_SIZE[1], 0.5 * sum(_SLAB_RANGE))
    spec = _ac_spec(
        f'3D eddy currents: copper slab in a tangential field ({order})', _SLAB_SIZE,
        [FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
         FeatureSpec('walls', 'magnetic_insulation', ['y_lo', 'y_hi']),
         FeatureSpec('applied', 'magnetic_field', ['z_lo', 'z_hi'], {'H_x': _SLAB_FIELD, 'H_y': 0.0, 'H_z': 0.0}),
         FeatureSpec('centre_B', 'probe', ['centre_point'], {'component': 'B_abs'})],
        _SLAB_CELL, materials=[MaterialSpec('copper', properties={'sigma_dc': _SLAB_SIGMA}, selection=['slab'])],
        geometry=[_box('slab', (0.0, 0.0, _SLAB_RANGE[0]), (_SLAB_SIZE[0], _SLAB_SIZE[1], _SLAB_RANGE[1])),
                  GeometrySpec('centre_point', 'point', dict(zip('xyz', centre)))],
        settings={'frequency': _SLAB_FREQUENCY, 'discretization': order})
    spec.derived_values = [DerivedValueSpec(_EDDY_LOSS_VALUE, f'{_MAGNETIC}_eddy_loss', [], GLOBAL_DERIVED_OPERATION)]
    return spec


def _slab_expected():
    """(eddy loss [W] over the window cross-section, |B| at the slab centre [T]) of the 1D phasor solution: H_x(z) =
    H0 cosh(k (z - zc)) / cosh(k d / 2), k = (1 + j) / delta; loss per area H0^2 Re(k tanh(k d / 2)) / sigma."""
    omega = 2.0 * math.pi * _SLAB_FREQUENCY
    depth = math.sqrt(2.0 / (omega * MU0 * _SLAB_SIGMA))
    wavenumber = (1.0 + 1.0j) / depth
    half = 0.5 * (_SLAB_RANGE[1] - _SLAB_RANGE[0])
    per_area = _SLAB_FIELD ** 2 * (wavenumber * cmath.tanh(wavenumber * half)).real / _SLAB_SIGMA
    return per_area * _SLAB_SIZE[0] * _SLAB_SIZE[1], MU0 * _SLAB_FIELD / abs(cmath.cosh(wavenumber * half)), depth


def _check_slab(results_by_name):
    loss, centre, depth = _slab_expected()
    checks = SubChecks()
    for order, results in results_by_name.items():
        tolerance = _SLAB_TOLERANCES[order]
        checks.add_relative(f'{order}_eddy_loss', _derived(results, _EDDY_LOSS_VALUE), loss, tolerance)
        checks.add_relative(f'{order}_centre_B', last_value(results, _MAGNETIC, 'centre_B'), centre, tolerance)
    return checks.result(skin_depth=depth)


# ---- magnetic_ac_3d_coil_inductance ----
_COIL_CELL = 4e-5                                   # m, Kuhn cubes (the magnet3d_fem_coil_energy_identity layout)
_COIL_CELLS = (12, 10, 10)
_COIL_BOXES = {'coil_outer': ((4, 2, 2), (8, 8, 8)), 'coil_inner': ((4, 4, 4), (8, 6, 6)),
               'core': ((2, 4, 4), (10, 6, 6))}
_COIL_PERMEABILITY = 50.0
_COIL_TURNS, _COIL_CURRENT = 50, 0.2                # -, A
_COIL_FREQUENCY = 1e3                               # Hz (no conductor: the field is the static one)
_IDENTITY_TOLERANCE = 1e-4                          # gauge regularisation 1e-6 x O(1) and float64 quadrature
_REFERENCE_TOLERANCE = 5e-2                         # A (edge) vs reduced scalar potential FEM on one P2 mesh
_BACKEND_TOLERANCE = 1e-8                           # double factors on both backends


def _coil_spec(order, backend='cpu', type_name=MAGNETIC_AC_3D_TYPE_NAME):
    """Square coil around x with a mu_dc 50 core filling its hole and beyond its ends, every face insulation."""
    geometry = [_box(name, *(tuple(index * _COIL_CELL for index in corner) for corner in corners))
                for name, corners in _COIL_BOXES.items()]
    geometry.append(GeometrySpec('winding', 'difference', {'base': 'coil_outer', 'subtract': ['coil_inner']}))
    settings = {'discretization': order}
    if type_name == MAGNETIC_AC_3D_TYPE_NAME:
        settings['frequency'] = _COIL_FREQUENCY
    return _ac_spec(f'3D coil inductance on tetrahedra ({type_name}, {order}, {backend})',
                    tuple(count * _COIL_CELL for count in _COIL_CELLS),
                    [FeatureSpec('coil', 'coil', ['winding'],
                                 {'axis': 'x', 'turns': _COIL_TURNS, 'current': _COIL_CURRENT})],
                    _COIL_CELL, materials=[MaterialSpec('core', properties={'mu_dc': _COIL_PERMEABILITY},
                                                        selection=['core'])],
                    geometry=geometry, settings=settings, backend=backend, type_name=type_name)


def _coil_runs():
    return {'quadratic': _coil_spec('quadratic'), 'linear': _coil_spec('linear'),
            'quadratic_gpu': _coil_spec('quadratic', 'gpu'),
            'reference': _coil_spec('quadratic', type_name='magnetostatics_3d')}


def _check_coil(results_by_name):
    """Energy identity W = L I^2 / 4 and R = 0 per AC run, the quadratic inductance against magnetostatics_3d's, and
    the gpu inductance against the cpu one (when the gpu run ran)."""
    checks = SubChecks()
    inductances = {}
    for run, results in results_by_name.items():
        coil = results.result(_MAGNETIC, 'coil')
        inductances[run] = float(coil['inductance'])
        if run == 'reference':
            continue
        energy = float(coil['energy'])
        checks.add_error(f'{run}_energy_identity', abs(energy - 0.25 * inductances[run] * _COIL_CURRENT ** 2) / energy,
                         _IDENTITY_TOLERANCE)
        reactance = 2.0 * math.pi * _COIL_FREQUENCY * inductances[run]
        checks.add_error(f'{run}_resistance', abs(float(coil['resistance'])) / reactance, _BACKEND_TOLERANCE)
    checks.add_error('quadratic_vs_magnetostatics_3d',
                     relative_error(inductances['quadratic'], inductances['reference']), _REFERENCE_TOLERANCE)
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


AC_FEM_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_ac_3d_coil_circuit',
        label='Magnetic fields AC 3D: coil driven by an external circuit',
        description=('The magnetic_ac_3d_coil_inductance coil (linear edge elements) with drive circuit in an '
                     f"external_circuit netlist '{_CIRCUIT_NETLIST.replace(chr(10), '; ')}': its current against 1 V "
                     '/ (R1 + Z_coil), Z_coil = R + j omega L of the same coil current-driven on the same mesh, and '
                     f'KVL V_coil + R1 I = 1 V; tolerance {_CIRCUIT_TOLERANCE:g} (the Schur complement of the field '
                     'factor is exact).'),
        specs=_circuit_runs, check=_check_circuit),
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
        name='magnetic_ac_3d_coil_inductance',
        label='Magnetic fields AC 3D: coil inductance and energy identity',
        description=(f'A square coil around x ({_COIL_TURNS} turns x {_COIL_CURRENT:g} A at {_COIL_FREQUENCY:g} Hz) '
                     f'with a mu_dc {_COIL_PERMEABILITY:g} core, no conductor, every face insulation, on Kuhn '
                     f'tetrahedra of {_COIL_CELL * 1e6:g} um ({_COIL_CELLS[0]} x {_COIL_CELLS[1]} x {_COIL_CELLS[2]} '
                     'cubes), quadratic and linear edge elements: the time-averaged energy (1/4) Re(a^H K a) equals L '
                     'I^2 / 4 of the coil inductance Im(Z) / omega (the coil load is orthogonal to gradients, so the '
                     f'gauge term only enters at the regularisation level; tolerance {_IDENTITY_TOLERANCE:g}) and R = '
                     '0 (no sigma_dc); the quadratic inductance against magnetostatics_3d (reduced scalar potential, '
                     f'quadratic) on the same mesh, tolerance {_REFERENCE_TOLERANCE:g} (the two discretisations '
                     'bracket the true value); the quadratic run on the gpu backend (Automatic: cuDSS with '
                     f'nvmath-python) against the cpu one, tolerance {_BACKEND_TOLERANCE:g} (skipped without a GPU).'),
        specs=_coil_runs, check=_check_coil, backends=('cpu', 'gpu'), heavy=True),
)
