"""Self-tests of the model mirror planes of the 3D vector-potential types (magnetic_fields_ac_3d and
magnetic_fields_transient_3d on builtin Kuhn tetrahedra): half models against the full ones. A busbar halved across its
width by a symmetry plane (its image in parallel), halved along its length by an antisymmetry plane through a terminal
(in series) and halved by a plane another physics declares; a coil cut by its midplane normal to its axis (its image in
series); the transient bar halved by a symmetry plane and the transient coil halved like the AC one; an AC copper cube in
an external field cut to its eighth by two antisymmetry planes and one symmetry plane. Kuhn cubes are
not mirror-symmetric, so a half and a full model hold different tetrahedra: their totals agree to the discretisation
error, the identities inside one model to round-off. Specs built fresh; registered by definition_ac3d and
definition_transient3d."""
from ...model.schema import GLOBAL_DERIVED_OPERATION, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import DerivedValueSpec, FeatureSpec, GeometrySpec, MaterialSpec, PhysicsSpec, StudySpec
from .selftests_3d import _box
from .selftests_ac_fem3d import (_COIL_BOXES, _COIL_CELL, _COIL_CELLS, _COIL_CURRENT, _COIL_PERMEABILITY,
                                 _COIL_TURNS, BUS_SIZE, MAGNETIC_AC_3D_TYPE_NAME, _ac_spec, _coil_spec, bus_spec,
                                 complex_result, result_impedance)
from .selftests_transient3d import (_BAR_CELL, _BAR_CURRENT, _BAR_SIGMA, _BAR_SIZE, _BAR_STEP, _BAR_STEPS,
                                    _BAR_VOLTAGE, _ENERGY_VALUE, _QUIET_GAUGE, _RL_STEP, COARSE_COIL_CELL,
                                    TRANSIENT_3D_TYPE_NAME, _derived, _scalar_value, _spec, _transient_coil_spec,
                                    with_coarse_cells)

_MAGNETIC = 'magnetic'
_ENERGY = 'W_unfolded'
_HALF_TOLERANCE = 2e-3          # half vs full busbar: the same 1D field on differently cut Kuhn cubes
_OTHER_TOLERANCE = 1e-10        # the plane declared by another physics: the very same system as the own symmetry
_EXACT_TOLERANCE = 1e-12        # a prescribed unfolded current, the image factors
_COIL_HALF_TOLERANCE = 1e-2     # half vs full coil inductance / energy (the coil inductance case's mesh accuracy)
_IDENTITY_TOLERANCE = 1e-4      # W = L I^2 / 4 (AC) or I lambda / 2 (transient) inside the half model
_BAR_RESISTANCE_TOLERANCE = 1e-10
_BAR_STEADY_TOLERANCE = 1e-4
_BAR_ENERGY_TOLERANCE = 2e-2


def _with_energy(spec):
    spec.derived_values.append(DerivedValueSpec(_ENERGY, f'{_MAGNETIC}_energy', [], GLOBAL_DERIVED_OPERATION))
    return spec


# ---- magnetic_ac_3d_mirror_busbar ----
_HALF_WIDTH = (BUS_SIZE[0], 0.5 * BUS_SIZE[1], BUS_SIZE[2])
_HALF_LENGTH = (0.5 * BUS_SIZE[0], BUS_SIZE[1], BUS_SIZE[2])
_PMC = 'perfect_magnetic_conductor'


def _other_physics_spec():
    """The half-width busbar whose y_lo mirror plane comes from a second (source-free) magnetic_fields_ac_3d physics
    'shadow' with a symmetry feature there; 'magnetic' itself sets the perfect magnetic conductor (sign +1) there."""
    spec = bus_spec('current', size=_HALF_WIDTH, faces={_PMC: ['y_lo', 'y_hi']},
                    title='3D busbar half model, mirror plane of another physics')
    settings = dict(spec.physics[0].settings)
    spec.physics.append(PhysicsSpec('shadow', MAGNETIC_AC_3D_TYPE_NAME, settings=settings,
                                    features=[FeatureSpec('mirror', 'symmetry', ['y_lo'])]))
    return _with_energy(spec)


def _busbar_runs():
    return {'full': _with_energy(bus_spec('current', title='3D busbar full model')),
            'half_width': _with_energy(bus_spec('current', size=_HALF_WIDTH,
                                                faces={'symmetry': ['y_lo'], _PMC: ['y_hi']},
                                                title='3D busbar half width (symmetry y_lo)')),
            'half_other': _other_physics_spec(),
            'half_length': _with_energy(bus_spec('current', size=_HALF_LENGTH,
                                                 faces={_PMC: ['y_lo', 'y_hi'], 'antisymmetry': ['x_hi']},
                                                 title='3D busbar half length (antisymmetry terminal x_hi)'))}


def _check_busbar(results_by_name):
    """Each half against the full busbar: unfolded impedance, current, energy, eddy_loss and conductor loss; the image
    factors; the plane of another physics against the own symmetry."""
    checks = SubChecks()
    results = {run: item.result(_MAGNETIC, 'bus') for run, item in results_by_name.items()}
    full = results['full']
    full_impedance = result_impedance(full)
    factors = {'half_width': (2.0, 1.0), 'half_other': (2.0, 1.0), 'half_length': (1.0, 2.0)}
    for run, (current_factor, voltage_factor) in factors.items():
        result = results[run]
        impedance = result_impedance(result)
        checks.add_error(f'{run}_impedance', abs(impedance - full_impedance) / abs(full_impedance), _HALF_TOLERANCE,
                         measured=[impedance.real, impedance.imag], expected=[full_impedance.real,
                                                                              full_impedance.imag])
        current = complex_result(result, 'current')
        checks.add_error(f'{run}_current', abs(current - complex_result(full, 'current')) / abs(current),
                         _EXACT_TOLERANCE)
        checks.add_error(f'{run}_factors', abs(float(result['current_factor']) - current_factor)
                         + abs(float(result['voltage_factor']) - voltage_factor), _EXACT_TOLERANCE)
        for key, value in (('energy', _ENERGY), ('eddy_loss', 'P_eddy')):
            checks.add_relative(f'{run}_{key}', _derived(results_by_name[run], value),
                                _derived(results_by_name['full'], value), _HALF_TOLERANCE)
        checks.add_relative(f'{run}_conductor_loss', result['loss'], full['loss'], _HALF_TOLERANCE)
    other, own = result_impedance(results['half_other']), result_impedance(results['half_width'])
    checks.add_error('other_physics_vs_own_symmetry', abs(other - own) / abs(own), _OTHER_TOLERANCE)
    return checks.result(impedance=[full_impedance.real, full_impedance.imag])


# ---- magnetic_ac_3d_mirror_coil / magnetic_transient_3d_mirror_coil ----
# The coil of magnetic_ac_3d_coil_inductance is symmetric about its midplane x = 6 cells: the half model keeps x >= 6
# cells (shifted to 0), half the turns, symmetry on x_lo
_HALF_COIL_SHIFT = _COIL_CELLS[0] // 2


def _half_coil_spec(type_name=MAGNETIC_AC_3D_TYPE_NAME):
    """The magnetic_ac_3d_coil_inductance coil cut by its midplane normal to its axis (x), quadratic."""
    geometry = []
    for name, (low, high) in _COIL_BOXES.items():
        low = (max(low[0] - _HALF_COIL_SHIFT, 0), *low[1:])
        high = (high[0] - _HALF_COIL_SHIFT, *high[1:])
        geometry.append(_box(name, *(tuple(index * _COIL_CELL for index in corner) for corner in (low, high))))
    geometry.append(GeometrySpec('winding', 'difference', {'base': 'coil_outer', 'subtract': ['coil_inner']}))
    settings = {'discretization': 'quadratic'}
    if type_name == MAGNETIC_AC_3D_TYPE_NAME:
        settings['frequency'] = 1e3
    cells = (_COIL_CELLS[0] - _HALF_COIL_SHIFT, *_COIL_CELLS[1:])
    return _ac_spec(f'3D coil half model ({type_name})', tuple(count * _COIL_CELL for count in cells),
                    [FeatureSpec('coil', 'coil', ['winding'],
                                 {'axis': 'x', 'turns': _COIL_TURNS // 2, 'current': _COIL_CURRENT}),
                     FeatureSpec('midplane', 'symmetry', ['x_lo'])],
                    _COIL_CELL, materials=[MaterialSpec('core', properties={'mu_dc': _COIL_PERMEABILITY},
                                                        selection=['core'])],
                    geometry=geometry, settings=settings, type_name=type_name)


def _check_ac_coil(results_by_name):
    """The half coil's unfolded inductance against the full one, W = L I^2 / 4 in the half model, mirror_factor 2."""
    checks = SubChecks()
    full, half = (results_by_name[run].result(_MAGNETIC, 'coil') for run in ('full', 'half'))
    checks.add_relative('inductance', half['inductance'], full['inductance'], _COIL_HALF_TOLERANCE)
    checks.add_relative('energy', half['energy'], full['energy'], _COIL_HALF_TOLERANCE)
    energy = float(half['energy'])
    checks.add_error('half_energy_identity', abs(energy - 0.25 * float(half['inductance']) * _COIL_CURRENT ** 2)
                     / energy, _IDENTITY_TOLERANCE)
    checks.add_error('mirror_factor', abs(float(half['mirror_factor']) - 2.0), _EXACT_TOLERANCE)
    return checks.result(inductances=[float(full['inductance']), float(half['inductance'])])


def _transient_half_coil_spec():
    """_half_coil_spec as one backward-Euler step at constant current (the _transient_coil_spec cells and settings)."""
    spec = with_coarse_cells(_half_coil_spec(TRANSIENT_3D_TYPE_NAME))
    physics = spec.physics[0]
    physics.settings.update({'time_step': _RL_STEP, 'time_scheme': 'backward_euler',
                             'gauge_regularization': _QUIET_GAUGE})
    physics.features[0].params.update({'drive': 'current', 'waveform': 'constant'})
    spec.study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _RL_STEP})
    spec.derived_values = [_scalar_value(_ENERGY_VALUE, 'energy')]
    return spec


def _check_transient_coil(results_by_name):
    """The half coil's unfolded energy and flux linkage against the full one, W = I lambda / 2 in the half model."""
    checks = SubChecks()
    full, half = (results_by_name[run].result(_MAGNETIC, 'coil') for run in ('full', 'half'))
    checks.add_relative('flux_linkage', half['flux_linkage'], full['flux_linkage'], _COIL_HALF_TOLERANCE)
    energies = {run: _derived(results_by_name[run], _ENERGY_VALUE) for run in ('full', 'half')}
    checks.add_relative('energy', energies['half'], energies['full'], _COIL_HALF_TOLERANCE)
    checks.add_error('half_energy_identity', abs(energies['half'] - 0.5 * _COIL_CURRENT * float(half['flux_linkage']))
                     / energies['half'], _IDENTITY_TOLERANCE)
    checks.add_error('mirror_factor', abs(float(half['mirror_factor']) - 2.0), _EXACT_TOLERANCE)
    return checks.result(energies=energies)


# ---- magnetic_transient_3d_mirror_bar ----
_HALF_BAR = (_BAR_SIZE[0], 0.5 * _BAR_SIZE[1], _BAR_SIZE[2])


def _bar_spec(drive, half):
    """The magnetic_transient_3d_solid_conductor bar (insulation everywhere), or its half y <= W / 2 with symmetry on
    the cut (y_lo of the half window)."""
    size = _HALF_BAR if half else _BAR_SIZE
    features = [FeatureSpec('bar', 'solid_conductor', ['bar'],
                            {'plus_face': 'x_lo', 'minus_face': 'x_hi', 'drive': drive, 'voltage': _BAR_VOLTAGE,
                             'current': _BAR_CURRENT, 'waveform': 'constant'})]
    if half:
        features.append(FeatureSpec('cut', 'symmetry', ['y_lo']))
    return _spec(f"3D transient bar {'half' if half else 'full'} model ({drive} drive)", size, features, _BAR_CELL,
                 [MaterialSpec('copper', properties={'sigma_dc': _BAR_SIGMA}, selection=['bar'])],
                 [_box('bar', (0.0, 0.0, 0.0), size)],
                 {'time_step': _BAR_STEP, 'time_scheme': 'bdf2', 'discretization': 'quadratic'},
                 _BAR_STEP * _BAR_STEPS, derived_values=[_scalar_value(_ENERGY_VALUE, 'energy')])


def _bar_runs():
    return {f"{drive}_{'half' if half else 'full'}": _bar_spec(drive, half)
            for drive in ('voltage', 'current') for half in (False, True)}


def _check_bar(results_by_name):
    """Per drive: the unfolded DC resistance against L / (sigma a b), the unfolded current (voltage drive) / voltage
    (current drive) and energy of the half against the full bar, current_factor 2."""
    resistance = _BAR_SIZE[0] / (_BAR_SIGMA * _BAR_SIZE[1] * _BAR_SIZE[2])
    checks = SubChecks()
    for drive, solved in (('voltage', 'current'), ('current', 'voltage')):
        full, half = (results_by_name[f'{drive}_{part}'].result(_MAGNETIC, 'bar') for part in ('full', 'half'))
        checks.add_relative(f'{drive}_half_resistance', half['resistance'], resistance, _BAR_RESISTANCE_TOLERANCE)
        checks.add_relative(f'{drive}_half_{solved}', half[solved], full[solved], _BAR_STEADY_TOLERANCE)
        checks.add_relative(f'{drive}_half_energy', _derived(results_by_name[f'{drive}_half'], _ENERGY_VALUE),
                            _derived(results_by_name[f'{drive}_full'], _ENERGY_VALUE), _BAR_ENERGY_TOLERANCE)
        checks.add_error(f'{drive}_current_factor', abs(float(half['current_factor']) - 2.0), _EXACT_TOLERANCE)
    return checks.result(resistance=resistance)


# ---- magnetic_ac_3d_mirror_external_field ----
_EXTERNAL_WINDOW, _EXTERNAL_CELL = 3e-3, 2.5e-4   # m: the full window cube (12 Kuhn cubes per side)
_EXTERNAL_CUBE = 1e-3                             # m: side of the centred copper cube
_EXTERNAL_FIELD, _EXTERNAL_FREQUENCY, _EXTERNAL_SIGMA = 1e-3, 5e3, 5.8e7   # T (B_z), Hz, S/m
_EXTERNAL_TOLERANCE = 5e-3                        # eighth vs full: other tetrahedra, a 3D eddy field (4 cells/side)
_EDDY = 'P_unfolded'


def _external_spec(eighth):
    """A copper cube centred in a uniform AC field B_z: the full window, or its eighth x, y, z >= centre with
    antisymmetry on x_lo / y_lo (B along them: the reference point on both) and symmetry on z_lo (B normal)."""
    size = 0.5 * _EXTERNAL_WINDOW if eighth else _EXTERNAL_WINDOW
    low = 0.0 if eighth else 0.5 * (_EXTERNAL_WINDOW - _EXTERNAL_CUBE)
    high = 0.5 * _EXTERNAL_CUBE if eighth else low + _EXTERNAL_CUBE
    features = [FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': 0.0, 'B_z': _EXTERNAL_FIELD})]
    if eighth:
        features += [FeatureSpec('odd', 'antisymmetry', ['x_lo', 'y_lo']), FeatureSpec('even', 'symmetry', ['z_lo'])]
    spec = _ac_spec(f"3D copper cube in an external field ({'eighth' if eighth else 'full'} model)", (size,) * 3,
                    features, _EXTERNAL_CELL,
                    materials=[MaterialSpec('copper', properties={'sigma_dc': _EXTERNAL_SIGMA}, selection=['cube'])],
                    geometry=[_box('cube', (low,) * 3, (high,) * 3)],
                    settings={'frequency': _EXTERNAL_FREQUENCY, 'discretization': 'quadratic'})
    spec.derived_values = [DerivedValueSpec(_EDDY, f'{_MAGNETIC}_eddy_loss', [], GLOBAL_DERIVED_OPERATION)]
    return _with_energy(spec)


def _check_external(results_by_name):
    """The eighth model's unfolded eddy_loss and energy against the full model's."""
    full, eighth = results_by_name['full'], results_by_name['eighth']
    checks = SubChecks()
    for name in (_EDDY, _ENERGY):
        checks.add_relative(name, _derived(eighth, name), _derived(full, name), _EXTERNAL_TOLERANCE)
    return checks.result()


MIRROR_AC_3D_CASES = (
    SelfTestCase(
        name='magnetic_ac_3d_mirror_external_field',
        label='Magnetic fields AC 3D: eighth model of a cube in an external field',
        description=(f'A {_EXTERNAL_CUBE * 1e3:g} mm copper cube centred in a {_EXTERNAL_WINDOW * 1e3:g} mm window '
                     f'({_EXTERNAL_CELL * 1e3:g} mm Kuhn cubes, quadratic) in the external_field B_z = '
                     f'{_EXTERNAL_FIELD:g} T at {_EXTERNAL_FREQUENCY:g} Hz, against its eighth with antisymmetry on '
                     'x_lo and y_lo (the field along them, the reference point on both) and symmetry on z_lo (the '
                     'field normal to it): the unfolded eddy_loss and energy against the full model '
                     f'({_EXTERNAL_TOLERANCE:g}: other tetrahedra).'),
        specs=lambda: {'full': _external_spec(False), 'eighth': _external_spec(True)}, check=_check_external,
        heavy=True),
    SelfTestCase(
        name='magnetic_ac_3d_mirror_busbar',
        label='Magnetic fields AC 3D: busbar half models on mirror planes',
        description=('The magnetic_ac_3d_solid_conductor busbar (current drive, 1 kHz) against three half models: '
                     'halved across its width with symmetry on y_lo (image in parallel: current_factor 2), halved '
                     'along its length with antisymmetry on x_hi as its minus terminal (image in series: '
                     'voltage_factor 2) and halved across its width by a symmetry feature of a second, source-free '
                     "magnetic_fields_ac_3d physics while 'magnetic' sets a perfect magnetic conductor there. "
                     f'Unfolded impedance, energy, eddy_loss and conductor loss against the full model '
                     f'({_HALF_TOLERANCE:g}: other tetrahedra), the prescribed unfolded current and the image factors '
                     f'({_EXACT_TOLERANCE:g}), the other-physics plane against the own symmetry '
                     f'({_OTHER_TOLERANCE:g}).'),
        specs=_busbar_runs, check=_check_busbar),
    SelfTestCase(
        name='magnetic_ac_3d_mirror_coil',
        label='Magnetic fields AC 3D: coil cut by its midplane',
        description=('The magnetic_ac_3d_coil_inductance coil (quadratic) against its half x >= midplane with '
                     f'{_COIL_TURNS // 2} turns and symmetry on the cut (x_lo): the unfolded inductance and energy '
                     f'against the full coil ({_COIL_HALF_TOLERANCE:g}), W = L I^2 / 4 inside the half model '
                     f'({_IDENTITY_TOLERANCE:g}), mirror_factor 2.'),
        specs=lambda: {'full': _coil_spec('quadratic'), 'half': _half_coil_spec()}, check=_check_ac_coil,
        heavy=True),
)

MIRROR_TRANSIENT_3D_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_mirror_bar',
        label='Magnetic fields transient 3D: solid conductor bar halved by a symmetry plane',
        description=('The magnetic_transient_3d_solid_conductor bar (voltage and current drive) against its half '
                     'across the width with symmetry on the cut (image in parallel, current_factor 2): the unfolded '
                     f'DC resistance against L / (sigma a b) ({_BAR_RESISTANCE_TOLERANCE:g}), the unfolded current '
                     f'(voltage drive) and voltage (current drive) after {_BAR_STEPS} steps against the full bar '
                     f'({_BAR_STEADY_TOLERANCE:g}) and its energy ({_BAR_ENERGY_TOLERANCE:g}: other tetrahedra).'),
        specs=_bar_runs, check=_check_bar),
    SelfTestCase(
        name='magnetic_transient_3d_mirror_coil',
        label='Magnetic fields transient 3D: coil cut by its midplane',
        description=('The magnetic_transient_3d_coil_energy coil (quadratic, '
                     f'{COARSE_COIL_CELL * 1e6:g} um Kuhn cubes, one backward-Euler step at constant current) '
                     'against its half with symmetry on the cut: the unfolded flux linkage and energy against '
                     f'the full coil ({_COIL_HALF_TOLERANCE:g}), W = I lambda / 2 inside the half model '
                     f'({_IDENTITY_TOLERANCE:g}), mirror_factor 2.'),
        specs=lambda: {'full': _transient_coil_spec('quadratic'), 'half': _transient_half_coil_spec()},
        check=_check_transient_coil),
)
