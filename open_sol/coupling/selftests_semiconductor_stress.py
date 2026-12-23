"""Self-tests of solid_semiconductor_stress (coupling/definitions_semiconductor_stress.py), cpu backend, coarse triangle
strips. The solid is clamped on its whole outline and uniform in stiffness, so a uniform initial stress stays as it is
(no displacement): the elastic strain C^-1 sigma0 and every reference are exact. Specs built fresh; registered by
definitions_semiconductor_stress."""
import math
from types import SimpleNamespace

import numpy as np

from ..core.constants import ELEMENTARY_CHARGE, EPS0, K_B, TENSOR_MESH, TRIANGLE_MESH
from ..core.model_check import STRICT
from ..model.schema import FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, cpu_defaults, float32_value, no_runs
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, StudySpec)

_COUPLING = 'solid_semiconductor_stress'   # = definitions_semiconductor_stress type name (not imported)
_SOLID, _DEVICE = 'solid', 'device'
_TEMPERATURE = 300.0                                   # K
_VT = K_B * _TEMPERATURE / ELEMENTARY_CHARGE           # V
_YOUNG, _POISSON = 1.3e11, 0.25                        # Pa, 1
_N_I, _MOBILITY_N, _MOBILITY_P = 1e16, 0.135, 0.048    # 1/m^3, m^2/(V s)
# silicon-like constants: Xi_d, Xi_u, a_v, b, d [eV]; pi_11, pi_12, pi_44 [1/Pa] of electrons and holes
_DEFORMATION = {'deformation_xi_d': 1.1, 'deformation_xi_u': 10.5, 'deformation_a_v': 2.0, 'deformation_b': -2.1,
                'deformation_d': -4.9}
_PI = {'pi_11_n': -102.2e-11, 'pi_12_n': 53.4e-11, 'pi_44_n': -13.6e-11, 'pi_11_p': 6.6e-11, 'pi_12_p': -1.1e-11,
       'pi_44_p': 138.1e-11}
_ELASTIC = {'youngs_modulus': _YOUNG, 'poisson_ratio': _POISSON}
_SILICON = {'n_intrinsic': _N_I, 'mobility_n': _MOBILITY_N, 'mobility_p': _MOBILITY_P, 'eps_dc': 11.7,
            'lifetime': 1e-6, **_ELASTIC}


def _rectangle(name, x0, x1, height):
    return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x1, 'y1': height})


def _device(name, features, settings=None):
    return PhysicsSpec(name, 'drift_diffusion', settings={'max_iterations': 100, 'temperature': _TEMPERATURE,
                                                          **(settings or {})}, features=features)


def _stressed_model(title, size, element, geometry, materials, devices, couplings, study=None, kind=TRIANGLE_MESH,
                    solid_settings=None):
    """Clamped solid + drift_diffusion physics on one uniform mesh."""
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_SOLID, 'solid_mechanics', settings={'discretization': 'linear', **(solid_settings or {})},
                             features=[FeatureSpec('clamp', 'fixed', ['x_lo', 'x_hi', 'y_lo', 'y_hi'])]), *devices],
        couplings=list(couplings),
        meshes=[MeshSpec(name='mesh', kind=kind, mode='uniform', dx=element)],
        solver_defaults=cpu_defaults(), study=study or StudySpec(type=STATIONARY_STUDY))


def _nodes(results, name):
    """(x [m], values) of a nodal field at the mesh nodes."""
    nodes, _, values = results.field(name).triangulation
    return np.asarray(nodes, dtype=np.float64)[:, 0], np.asarray(values, dtype=np.float64)


# ---- solid_semiconductor_stress_bands ----
# diode: abrupt pn junction (N_A 1e23 | N_D 2e23) at 0 V under a uniform sigma_xx along [100]: e_xx = S / E, e_yy = e_zz
#   = -nu e_xx, so the valleys shift by Xi_d t + Xi_u e_xx (once) and Xi_d t + Xi_u e_yy (twice), t = (1 - 2 nu)
# e_xx, and
#   the holes by a_v t +- |b (e_xx - e_yy)|. n_i^2 = n_i0^2 exp((dE_v - dE_c) / kT) everywhere (N P of every node) and
#   V_bi = V_T (asinh(N_D / 2 n_i) + asinh(N_A / 2 n_i)).
# graded: n-type bar with sigma_xx falling from 0 to -1 GPa along x, both contacts at 0 V: the bands bend, no current.
_DIODE_SIZE, _DIODE_ELEMENT, _DIODE_CONTACT = (1e-6, 4e-8), 5e-9, 1e-8
_ACCEPTORS, _DONORS = 1e23, 2e23
_DIODE_STRESS = -1e9                                   # Pa
_BAR_SIZE, _BAR_ELEMENT, _BAR_CONTACT, _BAR_DONORS = (2e-6, 1e-7), 2e-8, 1e-7, 1e22
_BAR_LENGTH = _BAR_SIZE[0] - 2.0 * _BAR_CONTACT
_NODE_TOLERANCE = 1e-5       # float32 fields, slot and material values
_ZERO_CURRENT = 1e-7         # x the current of one thermal voltage across the bar (Newton 1e-8 per unknown)
_BENDING = 0.01              # V: the graded strain must bend the bands at least this much (about 0.05 expected)


def _bands_specs():
    bands_only = {'band_edges': True, 'mobility': False}
    length, height = _DIODE_SIZE
    diode = _stressed_model(
        'Self-test: uniformly stressed pn junction at zero bias', _DIODE_SIZE, _DIODE_ELEMENT,
        [_rectangle('p_side', 0.0, 0.5 * length, height), _rectangle('n_side', 0.5 * length, length, height),
         _rectangle('anode', 0.0, _DIODE_CONTACT, height),
         _rectangle('cathode', length - _DIODE_CONTACT, length, height)],
        [MaterialSpec('silicon', properties={**_SILICON, **_DEFORMATION, 'initial_stress_xx': _DIODE_STRESS},
                      selection=['all'])],
        [_device(_DEVICE, [FeatureSpec('p_doping', 'doping', ['p_side'], {'acceptors': _ACCEPTORS}),
                           FeatureSpec('n_doping', 'doping', ['n_side'], {'donors': _DONORS}),
                           FeatureSpec('anode', 'ohmic_contact', ['anode'], {'voltage': 0.0}),
                           FeatureSpec('cathode', 'ohmic_contact', ['cathode'], {'voltage': 0.0})])],
        [CouplingSpec('stress', _COUPLING, _SOLID, _DEVICE, params=bands_only)])
    length, height = _BAR_SIZE
    graded = _stressed_model(
        'Self-test: n-type bar under a graded stress at zero bias', _BAR_SIZE, _BAR_ELEMENT,
        [_rectangle('left', 0.0, _BAR_CONTACT, height), _rectangle('right', length - _BAR_CONTACT, length, height)],
        [MaterialSpec('silicon', properties={**_SILICON, **_DEFORMATION, 'initial_stress_xx': f'-1e9 * x / {length!r}'},
                      selection=['all'])],
        [_device(_DEVICE, [FeatureSpec('n_doping', 'doping', ['all'], {'donors': _BAR_DONORS}),
                           FeatureSpec('left', 'ohmic_contact', ['left'], {'voltage': 0.0}),
                           FeatureSpec('right', 'ohmic_contact', ['right'], {'voltage': 0.0})])],
        [CouplingSpec('stress', _COUPLING, _SOLID, _DEVICE, params=bands_only)])
    return {'diode': diode, 'graded': graded}


def _uniaxial_shifts(stress):
    """(dE_c, dE_v) [eV] of a uniaxial stress along [100] (the case comment)."""
    xi_d, xi_u, a_v, b, _ = (float32_value(value) for value in _DEFORMATION.values())
    along = stress / _YOUNG
    across = -_POISSON * along
    trace = along + 2.0 * across
    one, two = xi_d * trace + xi_u * along, xi_d * trace + xi_u * across
    conduction = -_VT * math.log((math.exp(-one / _VT) + 2.0 * math.exp(-two / _VT)) / 3.0)
    split = abs(b * (along - across))
    return conduction, a_v * trace + _VT * math.log(math.cosh(split / _VT))


def _check_bands(results_by_name):
    checks = SubChecks()
    conduction, valence = _uniaxial_shifts(_DIODE_STRESS)
    squared = _N_I ** 2 * math.exp((valence - conduction) / _VT)
    n_i = math.sqrt(squared)
    diode = results_by_name['diode']
    product = _nodes(diode, f'{_DEVICE}.N')[1] * _nodes(diode, f'{_DEVICE}.P')[1]
    checks.add_error('n_i_squared', float(np.max(np.abs(product / squared - 1.0))), _NODE_TOLERANCE,
                     expected_ratio=squared / _N_I ** 2)
    checks.add_relative('built_in_voltage', np.ptp(_nodes(diode, f'{_DEVICE}.V')[1]),
                        _VT * (math.asinh(_DONORS / (2.0 * n_i)) + math.asinh(_ACCEPTORS / (2.0 * n_i))),
                        _NODE_TOLERANCE)
    graded = results_by_name['graded']
    unit = ELEMENTARY_CHARGE * _MOBILITY_N * _BAR_DONORS * _BAR_SIZE[1] * _VT / _BAR_LENGTH
    for name in ('left', 'right'):
        table = graded.result(_DEVICE, name)
        largest = max(abs(table['electron_current']), abs(table['hole_current']))
        checks.add_error(f'zero_bias_current_{name}', largest / unit, _ZERO_CURRENT)
    checks.add_bound('band_bending', np.ptp(_nodes(graded, f'{_DEVICE}.V')[1]), _BENDING, at_least=True)
    return checks.result()


# ---- solid_semiconductor_stress_mobility ----
# Bars (contacts on x < 0.1 um and x > 1.9 um) under a uniform stress along x ('along') or y ('across'); 'cube' is
# n-type with the current along [100], 'turned' p-type with the cube axes turned by 45 deg about z (x along [110]):
# Delta = pi_11 S, pi_12 S and (pi_11 + pi_12 +- pi_44) S / 2, no off-diagonal part, so psi stays linear and I = q
# (mu_n n /
# (1 + Delta_n) + mu_p p / (1 + Delta_p)) H V / L exactly.
_BAR_STRESS, _BAR_VOLTAGE, _MOBILITY_TOLERANCE = 1e8, 0.05, 2e-6   # Pa, V, float32 material values and slot


def _mobility_spec(component):
    length, height = _BAR_SIZE
    contacts = [FeatureSpec('left', 'ohmic_contact', ['left'], {'voltage': _BAR_VOLTAGE}),
                FeatureSpec('right', 'ohmic_contact', ['right'], {'voltage': 0.0})]
    mobility_only = {'band_edges': False, 'mobility': True}
    return _stressed_model(
        f'Self-test: piezoresistive mobility, stress along {component[0]}', _BAR_SIZE, _BAR_ELEMENT,
        [_rectangle('left', 0.0, _BAR_CONTACT, height), _rectangle('right', length - _BAR_CONTACT, length, height)],
        [MaterialSpec('silicon', properties={**_SILICON, **_PI, f'initial_stress_{component}': _BAR_STRESS},
                      selection=['all'])],
        [_device('cube', [FeatureSpec('doping', 'doping', ['all'], {'donors': _BAR_DONORS}), *contacts]),
         _device('turned', [FeatureSpec('doping', 'doping', ['all'], {'acceptors': _BAR_DONORS}), *contacts])],
        [CouplingSpec('stress_cube', _COUPLING, _SOLID, 'cube', params=mobility_only),
         CouplingSpec('stress_turned', _COUPLING, _SOLID, 'turned', params={**mobility_only, 'euler_phi': 45.0})])


def _bar_current(carriers, changes):
    electrons, holes = carriers
    conductivity = ELEMENTARY_CHARGE * (float32_value(_MOBILITY_N) * electrons / (1.0 + changes[0])
                                        + float32_value(_MOBILITY_P) * holes / (1.0 + changes[1]))
    return conductivity * _BAR_SIZE[1] * _BAR_VOLTAGE / _BAR_LENGTH


def _check_mobility(results_by_name):
    checks = SubChecks()
    majority = 0.5 * _BAR_DONORS + math.sqrt((0.5 * _BAR_DONORS) ** 2 + _N_I ** 2)
    minority = _N_I ** 2 / majority
    pi = {name: float32_value(value) for name, value in _PI.items()}
    for run, entry, sign in (('along', 'pi_11', 1.0), ('across', 'pi_12', -1.0)):
        results = results_by_name[run]
        cube = [pi[f'{entry}_{carrier}'] * _BAR_STRESS for carrier in 'np']
        turned = [0.5 * (pi[f'pi_11_{carrier}'] + pi[f'pi_12_{carrier}'] + sign * pi[f'pi_44_{carrier}']) * _BAR_STRESS
                  for carrier in 'np']
        checks.add_relative(f'{run}_electrons_100', results.result('cube', 'left')['current'],
                            _bar_current((majority, minority), cube), _MOBILITY_TOLERANCE)
        checks.add_relative(f'{run}_holes_110', results.result('turned', 'left')['current'],
                            _bar_current((minority, majority), turned), _MOBILITY_TOLERANCE)
    return checks.result()


# ---- solid_semiconductor_stress_polarization ----
# Series stack along x: contact (0 V, an undoped semiconductor, psi = 0), 20 nm of that semiconductor, a 20 nm
# dielectric, a 30 nm polar layer, a gate at V_g; c axis along +x, uniform uniaxial stress. D = eps E + P is one number:
#   D = (-V_g + P d_p / eps_p) / sum(d / eps)   ('compensated': the surface charge cancels P . n, so P drops out)
# psi is linear in every layer, the field steps by the sheet charge at the dielectric (sheet_step: D / eps_d - (D - P) /
# eps_p), and the gate, which touches the polar layer, holds the free charge -D H. The carriers of the undoped film (n_i
# 1e16) are about 1e-6 of D.
_STACK_ELEMENT, _STACK_HEIGHT = 5e-9, 2e-8
_STACK = (('contact', 2e-8, 11.7), ('film', 2e-8, 11.7), ('dielectric', 2e-8, 4.0), ('polar', 3e-8, 10.0),
          ('gate', 2e-8, 4.0))                        # (object, width [m], eps_r)
_GATE_VOLTAGE, _STACK_STRESS = 0.05, 1e8               # V, Pa
_P_SP, _E31, _E33, _E15 = -2e-3, -0.4, 0.8, -0.3       # C/m^2 (made-up crystal, weak enough for an empty film)
_POLARIZATION_TOLERANCE = 1e-5


def _polarization_specs():
    edges = np.concatenate([[0.0], np.cumsum([width for _, width, _ in _STACK])])
    features = [FeatureSpec('contact', 'ohmic_contact', ['contact'], {'voltage': 0.0}),
                FeatureSpec('gate', 'gate', ['gate'], {'voltage': _GATE_VOLTAGE})]
    materials = []
    for name, _, eps_r in _STACK:
        properties = {**(_SILICON if name in ('contact', 'film') else _ELASTIC), 'eps_dc': eps_r,
                      'initial_stress_xx': _STACK_STRESS}
        if name == 'polar':
            properties.update(polarization_spontaneous=_P_SP, polarization_e31=_E31, polarization_e33=_E33,
                              polarization_e15=_E15)
        materials.append(MaterialSpec(f'{name}_material', properties=properties, selection=[name]))
    return {'run': _stressed_model(
        'Self-test: polar layer in a series stack', (float(edges[-1]), _STACK_HEIGHT), _STACK_ELEMENT,
        [_rectangle(name, float(edges[index]), float(edges[index + 1]), _STACK_HEIGHT)
         for index, (name, _, _) in enumerate(_STACK)],
        materials, [_device(name, list(features)) for name in ('bound', 'compensated')],
        [CouplingSpec(f'stress_{name}', _COUPLING, _SOLID, name, params={
            'band_edges': False, 'mobility': False, 'polarization': True, 'polarization_surfaces': name,
            'euler_theta': 90.0, 'euler_psi': 90.0}) for name in ('bound', 'compensated')])}


def _check_polarization(results_by_name):
    checks, results = SubChecks(), results_by_name['run']
    along = _STACK_STRESS / _YOUNG
    polarization = _P_SP + _E31 * 2.0 * (-_POISSON * along) + _E33 * along
    widths = np.array([width for _, width, _ in _STACK[1:4]])
    permittivity = EPS0 * np.array([eps_r for _, _, eps_r in _STACK[1:4]])
    corners = _STACK[0][1] + np.concatenate([[0.0], np.cumsum(widths)])
    for name, vector in (('bound', polarization), ('compensated', 0.0)):
        displacement = (-_GATE_VOLTAGE + vector * widths[2] / permittivity[2]) / np.sum(widths / permittivity)
        field = (displacement - vector * np.array([0.0, 0.0, 1.0])) / permittivity
        potential = np.concatenate([[0.0], -np.cumsum(field * widths)])
        x, values = _nodes(results, f'{name}.V')
        error = np.max(np.abs(values - np.interp(x, corners, potential))) / np.ptp(potential)
        checks.add_error(f'{name}_potential', float(error), _POLARIZATION_TOLERANCE, sheet_step=field[1] - field[2])
        checks.add_relative(f'{name}_gate_charge', results.result(name, 'gate')['charge'],
                            -displacement * _STACK_HEIGHT, _POLARIZATION_TOLERANCE)
    return checks.result()


# ---- solid_semiconductor_stress_rules ----
def _rule_spec(params=None, properties=None, device_features=(), device_settings=None, **options):
    contact = FeatureSpec('contact', 'ohmic_contact', ['contact'], {'voltage': 0.0})
    return _stressed_model(
        'Self-test: stress coupling validation rule', (1e-6, 1e-6), 2.5e-7,
        [_rectangle('contact', 0.0, 2.5e-7, 1e-6)],
        [MaterialSpec('silicon', properties={name: value for name, value in {
            **_SILICON, **_DEFORMATION, **_PI, **(properties or {})}.items() if value is not None}, selection=['all'])],
        [_device(_DEVICE, [contact, *device_features], device_settings)],
        [CouplingSpec('stress', _COUPLING, _SOLID, _DEVICE, params=dict(params or {}))], **options)


def _rule_cases():
    """{name: (spec, phrase of the expected error; None: no error)}."""
    mirror = FeatureSpec('mirror', 'symmetry', ['x_hi'])
    return {
        'valid': (_rule_spec(), None),
        'every effect off': (_rule_spec({'band_edges': False, 'mobility': False}), 'every effect is off'),
        'missing constant': (_rule_spec(properties={'pi_44_p': None}), 'does not set pi_44_p'),
        'no polar material': (_rule_spec({'polarization': True}), 'no material sets the polarization_* constants'),
        'part of the polar constants': (_rule_spec({'polarization': True}, {'polarization_e33': 0.7}),
                                        'does not set polarization_spontaneous'),
        'piezoelectric solid': (_rule_spec(solid_settings={'piezoelectric': True}), 'would count twice'),
        'tensor mesh': (_rule_spec(kind=TENSOR_MESH), 'does not run on triangles'),
        'solved harmonic solid': (_rule_spec(study=StudySpec(type=FREQUENCY_RESPONSE_STUDY,
                                                             settings={'frequencies': [1e6]})), 'no static state'),
        'mirror across a tilted crystal': (_rule_spec({'euler_phi': 20.0}, device_features=[mirror]),
                                           'but the crystal is not'),
    }


def _shift_checks(checks):
    """The laws in turned axes and the strain limits, without a model."""
    from ..core.constants import DTYPE
    from ..physics.potential.piezoresistive import crystal_rotation
    from ..physics.semiconductor.stress_effects import BandEdgeShift, band_edge_shifts, polarization_vector
    xi_d, xi_u, a_v, b, d = _DEFORMATION.values()
    potentials = np.array([[value] for value in _DEFORMATION.values()])
    # x along [110], y along [001]: e_xx (model) = e gives e_11 = e_22 = e_12 = e / 2 in cube axes
    strain = 5e-3
    shifts = band_edge_shifts(np.array([[strain], [0.0], [0.0], [0.0]]), potentials, crystal_rotation(45.0, 90.0, 0.0),
                              _VT)
    pair, single = xi_d * strain + 0.5 * xi_u * strain, xi_d * strain
    conduction = -_VT * math.log((2.0 * math.exp(-pair / _VT) + math.exp(-single / _VT)) / 3.0)
    split = 0.5 * strain * math.hypot(b, d)
    checks.add_relative('turned_conduction', shifts[0, 0], conduction, 1e-12)
    checks.add_relative('turned_valence', shifts[1, 0], a_v * strain + _VT * math.log(math.cosh(split / _VT)), 1e-12)
    # c along +y: P_y = P_sp + e31 (e_xx + e_zz) + e33 e_yy, P_x = 2 e15 e_xy
    vector = polarization_vector(np.array([[1e-3], [2e-3], [3e-3], [4e-3]]),
                                 np.array([[_P_SP], [_E31], [_E33], [_E15]]), crystal_rotation(0.0, 90.0, 0.0))
    checks.add_relative('c_along_y', vector[1, 0], _P_SP + _E31 * 4e-3 + _E33 * 2e-3, 1e-12)
    checks.add_relative('shear_along_x', vector[0, 0], 2.0 * _E15 * 4e-3, 1e-12)

    def strain_of(stress, piezoelectric=False):
        lame, shear = _YOUNG * _POISSON / ((1.0 + _POISSON) * (1.0 - 2.0 * _POISSON)), _YOUNG / (2.0 * (1.0 + _POISSON))
        block = lame * np.pad(np.ones((3, 3)), (0, 1)) + shear * np.diag([2.0, 2.0, 2.0, 1.0])
        solid = SimpleNamespace(name=_SOLID, piezoelectric=piezoelectric, _stiffness=SimpleNamespace(
            solid=np.array([True]),
            entry=lambda first, second: np.array([block['1236'.index(first), '1236'.index(second)]], dtype=DTYPE)))
        return BandEdgeShift('stress', np.eye(3))._elastic_strain(
            solid, np.array([[stress], [0.0], [0.0], [0.1 * stress]]), np.array([0]), STRICT)

    found = strain_of(1e8)
    expected = 1e8 / _YOUNG * np.array([1.0, -_POISSON, -_POISSON, 0.1 * (1.0 + _POISSON)])
    checks.add_error('elastic_strain', float(np.max(np.abs(found[:, 0] / expected - 1.0))), 1e-6)
    checks.add_raises('strain_limit', lambda: strain_of(1e10))
    checks.add_raises('piezoelectric_stress', lambda: strain_of(1e8, piezoelectric=True))


def _check_rules(results_by_name):
    from ..model.validate import validate
    checks = SubChecks()
    for name, (spec, phrase) in _rule_cases().items():
        errors = [issue.message for issue in validate(spec) if issue.level == 'error']
        passed = not errors if phrase is None else any(phrase in message for message in errors)
        checks.add(name, passed, errors=[] if passed else errors[:3])
    _shift_checks(checks)
    return checks.result()


SEMICONDUCTOR_STRESS_CASES = (
    SelfTestCase(
        name='solid_semiconductor_stress_bands', label='Stress in semiconductors: band edges of a strained pn junction',
        description=(f'cpu triangles, clamped solid. A pn junction (N_A {_ACCEPTORS:g}, N_D {_DONORS:g} 1/m^3) at 0 V '
                     'under '
                     f'a uniform initial_stress_xx of {_DIODE_STRESS:g} Pa along [100]: N P of every node against '
                     'n_i0^2 '
                     'exp((dE_v - dE_c) / kT) with the closed-form deformation-potential shifts, and the built-in '
                     f'voltage V_T (asinh(N_D / 2 n_i) + asinh(N_A / 2 n_i)); tolerance {_NODE_TOLERANCE:g} (float32 '
                     'fields and slot). An n-type bar whose stress grows along x to -1 GPa, both contacts at 0 V: the '
                     f'bands bend by more than {_BENDING:g} V and each carrier current stays below {_ZERO_CURRENT:g} '
                     'of '
                     'the ohmic current of one thermal voltage. Tolerances reasoned, not calibrated.'),
        specs=_bands_specs, check=_check_bands),
    SelfTestCase(
        name='solid_semiconductor_stress_mobility', label='Stress in semiconductors: piezoresistive mobility of a bar',
        description=(f'cpu triangles, clamped solid with a uniform initial stress of {_BAR_STRESS:g} Pa along or '
                     'across '
                     'the current; an n-type bar with x along [100] (Delta = pi_11 S, pi_12 S) and a p-type bar with x '
                     'along [110] (Delta = (pi_11 + pi_12 +- pi_44) S / 2). The contact current equals q (mu_n n / (1 '
                     '+ '
                     'Delta_n) + mu_p p / (1 + Delta_p)) H V / L exactly (linear potential); tolerance '
                     f'{_MOBILITY_TOLERANCE:g} (float32 material values and slot; reasoned, not calibrated).'),
        specs=lambda: {'along': _mobility_spec('xx'), 'across': _mobility_spec('yy')}, check=_check_mobility),
    SelfTestCase(
        name='solid_semiconductor_stress_polarization', label='Stress in semiconductors: polar layer in a stack',
        description=('cpu triangles, clamped solid under a uniform uniaxial stress. Undoped film, dielectric, polar '
                     'layer '
                     '(c axis along x, spontaneous + piezoelectric polarisation) and gate in series: D = (-V_g + P '
                     'd_p / '
                     'eps_p) / sum(d / eps). The nodal potential (its slope steps by the sheet charge) and the gate '
                     'charge -D H, with the bound charge kept and compensated (P drops out); tolerance '
                     f'{_POLARIZATION_TOLERANCE:g} (carriers of the undoped film about 1e-6; reasoned, not '
                     'calibrated).'),
        specs=_polarization_specs, check=_check_polarization),
    SelfTestCase(
        name='solid_semiconductor_stress_rules', label='Stress in semiconductors: refusals and laws in turned axes',
        description=('No model run. Validation of solid_semiconductor_stress: a valid model, no effect, missing '
                     'constants, no '
                     'or half a polar material, a piezoelectric solid, a tensor mesh, a harmonic solid, a mirror plane '
                     'across a tilted crystal. Closed forms: the band edge shifts of a strain along [110], the '
                     'polarisation of a crystal grown along y (relative 1e-12), the elastic strain of a uniaxial '
                     'stress '
                     'with shear (float32 stiffness, 1e-6), and the refusal of a strain above 0.05 and of a '
                     'piezoelectric solid.'),
        specs=no_runs, check=_check_rules),
)
