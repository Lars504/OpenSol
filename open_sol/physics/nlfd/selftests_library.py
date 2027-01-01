"""Self-tests of the crystal classes -42m and -6m2, the general chi(3) table and the nonlinear data of the material
library (tensor algebra, validation and one CPU build; nothing is solved)."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import C0
from ...model.schema import SelfTestCase
from ...model.spec import GeometrySpec, MaterialSpec
from .selftests import _STRIP_CELL, _STRIP_ROWS, _channel_strip_spec, _result

_TOLERANCE = 1e-12   # relative: products of a few float64 rotations
_ANGLES = (0.7, 0.4)   # theta (from the c axis), phi (from crystal x) of the effective coefficients [rad]


def _group_generators():
    """{class: orthogonal matrices generating its point group in the axis setting of tensors.CRYSTAL_CLASSES}."""
    quarter = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])   # -4 about z
    c, s = math.cos(2.0 * math.pi / 3.0), math.sin(2.0 * math.pi / 3.0)
    third = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return {'-42m': (quarter, np.diag([1.0, -1.0, -1.0])),
            '-6m2': (third, np.diag([1.0, 1.0, -1.0]), np.diag([-1.0, 1.0, 1.0]))}


def _closed_group(generators):
    """Every element of the finite group of the generators."""
    elements = [np.eye(3)]
    for element in elements:   # grows while it is walked
        for generator in generators:
            product = generator @ element
            if not any(np.allclose(product, known) for known in elements):
                elements.append(product)
    return elements


def _check_crystal_classes(results):
    from .tensors import CRYSTAL_CLASSES, chi2_from_voigt, rotate_tensor, voigt_matrix
    violations, worst = [], 0.0
    values = {'d14': 0.7, 'd36': 1.1, 'd22': 1.3}
    tensors = {}
    for crystal_class, generators in _group_generators().items():
        names = CRYSTAL_CLASSES[crystal_class]
        tensor = chi2_from_voigt(voigt_matrix(crystal_class, {name: values[name] for name in names}))
        tensors[crystal_class] = tensor
        for generator in generators:
            worst = max(worst, float(np.max(np.abs(rotate_tensor(tensor, generator) - tensor))))
        # the group average of every general d has exactly as many free coefficients as the class
        group = _closed_group(generators)
        order = {'-42m': 8, '-6m2': 12}[crystal_class]
        if len(group) != order:
            violations.append(f'{crystal_class}: {len(group)} group elements, expected {order}')
        averages = []
        for name in CRYSTAL_CLASSES['general']:
            basis = chi2_from_voigt(voigt_matrix('general', {name: 1.0}))
            averages.append(sum(rotate_tensor(basis, element) for element in group).ravel() / len(group))
        rank = int(np.linalg.matrix_rank(np.array(averages), tol=1e-9))
        if rank != len(names):
            violations.append(f'{crystal_class}: the group allows {rank} coefficients, the class has {len(names)}')

    # effective coefficients of the ordinary (o) and extraordinary (e) waves along (theta, phi)
    theta, phi = _ANGLES
    ordinary = np.array([math.sin(phi), -math.cos(phi), 0.0])
    extraordinary = np.array([-math.cos(theta) * math.cos(phi), -math.cos(theta) * math.sin(phi), math.sin(theta)])

    def effective(crystal_class, out, first, second):
        return 0.5 * float(np.einsum('ijk,i,j,k', tensors[crystal_class], out, first, second))

    expected = {
        ('-42m', 'ooe'): -values['d36'] * math.sin(theta) * math.sin(2.0 * phi),
        ('-42m', 'eoe'): 0.5 * (values['d14'] + values['d36']) * math.sin(2.0 * theta) * math.cos(2.0 * phi),
        ('-6m2', 'ooe'): -values['d22'] * math.cos(theta) * math.sin(3.0 * phi),
        ('-6m2', 'eoe'): values['d22'] * math.cos(theta) ** 2 * math.cos(3.0 * phi)}
    waves = {'o': ordinary, 'e': extraordinary}
    for (crystal_class, kind), reference in expected.items():   # two inputs, then the generated wave
        measured = effective(crystal_class, waves[kind[2]], waves[kind[0]], waves[kind[1]])
        worst = max(worst, abs(measured - reference))
    return _result(violations, {'worst_deviation': worst}, worst, _TOLERANCE)


def _pair_rows(ratio, tpa_ratio, ordered=(1, 2, 2)):
    """Rows iiii (ratios 1) and iijj of a tensor with cubic form; `ordered`: which index order names the pair."""
    rows = [(1111.0 * i, 1.0, 1.0) for i in (1, 2, 3)]
    for i in (1, 2, 3):
        for j in (1, 2, 3):
            if i != j:
                sources = [i if digit == 1 else j for digit in ordered]
                rows.append((float(f'{i}{sources[0]}{sources[1]}{sources[2]}'), ratio, tpa_ratio))
    return rows


def _refusal(function, *args):
    """Text of the ValueError of a call, None when it is accepted."""
    try:
        function(*args)
    except ValueError as exc:
        return str(exc)
    return None


def _check_general_chi3(results):
    from .media_params import chi3_in_crystal_axes
    from .tensors import chi3_cubic, chi3_general, chi3_isotropic
    chi_xxxx = 2.5e-19 - 3e-21j
    violations, worst = [], 0.0

    def compare(tensor, reference):
        return float(np.max(np.abs(tensor - reference)) / abs(chi_xxxx))

    third, rho = 1.0 / 3.0, 1.27
    worst = max(worst, compare(chi3_general(_pair_rows(third, third), chi_xxxx), chi3_isotropic(chi_xxxx)))
    for ordered in ((1, 2, 2), (2, 1, 2), (2, 2, 1)):   # one row fills its permutations, whichever names it
        worst = max(worst, compare(chi3_general(_pair_rows(rho / 3.0, rho / 3.0, ordered), chi_xxxx),
                                   chi3_cubic(chi_xxxx, rho)))
    split = chi3_general(_pair_rows(rho / 3.0, 0.1), chi_xxxx)   # own ratio of the two-photon part
    worst = max(worst, compare(split.real, chi3_cubic(chi_xxxx.real, rho)),
                compare(split.imag, chi3_cubic(chi_xxxx.imag, 0.3)))
    if chi3_general(_pair_rows(third, third), chi_xxxx.real).dtype != np.float64:
        violations.append('a tensor without loss is not real')

    refused = {
        'permuted components with different values': [(1122.0, 0.4, 0.4), (1212.0, 0.5, 0.4)],
        'index 4': [(1124.0, 1.0, 0.0)], 'three digits': [(112.0, 1.0, 0.0)], 'not an integer': [(1122.5, 1.0, 0.0)],
        'gain': [(1111.0, 1.0, -1.0)]}
    for what, rows in refused.items():
        if _refusal(chi3_general, rows, chi_xxxx) is None:
            violations.append(f'accepted: {what}')
    if _refusal(chi3_general, [(1122.0, 0.4, 0.4), (1212.0, 0.4, 0.4)], chi_xxxx) is not None:
        violations.append('refused: the same value given twice')
    if _refusal(chi3_in_crystal_axes, {'tensor': 'general', 'chi3_ratios': None}, chi_xxxx) is None:
        violations.append("accepted: tensor 'general' without its table")
    return _result(violations, {'worst_relative_deviation': worst}, worst, _TOLERANCE)


# ---- library data ----
_PUMP = 1.064e-6                    # m: the wavelength of the lithium niobate data
_KERR_SLAB = (240, 260)             # cells of the silicon slab behind the lithium niobate one (cells 200 - 220)


def _library_spec(features):
    """Strip with a lithium niobate slab 'nl_slab' and a silicon slab 'kerr_slab' (both library entries) in vacuum, pump
    p and its second harmonic; features {name: (type, selection, params)} replace the medium."""
    spec = _channel_strip_spec(
        'library data', MaterialSpec('background', properties={'eps_r': 1.0}, selection=['all']), 20,
        ('chi2_medium', {'crystal_class': 'material'}),
        [('p', 'ez', {'definition': 'wavelength', 'wavelength': _PUMP}),
         ('sh', 'ez', {'definition': 'combination', 'combination': '2 p'})], [('pump', 'p', 1e7)], [])
    first, last = _KERR_SLAB
    spec.geometry.append(GeometrySpec('kerr_slab', 'rectangle', {
        'x0': first * _STRIP_CELL, 'y0': 0.0, 'x1': last * _STRIP_CELL, 'y1': _STRIP_ROWS * _STRIP_CELL}))
    spec.materials += [MaterialSpec('niobate', library='lithium_niobate_z_cut', properties={'sigma_e': 0.0},
                                    selection=['nl_slab']),
                       MaterialSpec('wafer', library='silicon', properties={'sigma_e': 0.0}, selection=['kerr_slab'])]
    medium = next(feature for feature in spec.physics[0].features if feature.name == 'nonlinear')
    others = [feature for feature in spec.physics[0].features if feature is not medium]
    spec.physics[0].features = others + [
        replace(medium, name=name, type=feature_type, selection=list(selection), params=dict(params))
        for name, (feature_type, selection, params) in features.items()]
    spec.solver_defaults.backend = 'cpu'
    return spec


def _extraordinary_axes(material, optical):
    """Axes of a library entry with a permittivity of their own: in its optical dict, or the one whose poles differ."""
    from ..em.materials import POLE_AXES, AxisPole
    if not any(isinstance(pole, AxisPole) for pole in material.em or ()):
        return [axis for axis in POLE_AXES if f'eps_{axis}{axis}' in optical]
    poles = {axis: [entry.pole for entry in material.em if entry.axis == axis] for axis in POLE_AXES}
    return [axis for axis in POLE_AXES if all(poles[axis] != poles[other] for other in POLE_AXES if other != axis)]


def _library_entries(violations):
    """Every nonlinear entry: a known class and its coefficients, plausible sizes, an index that fits the entry and an
    optic axis exactly where the optical data are uniaxial. Returns the names with data."""
    from ...materials import REGISTRY
    from .tensors import voigt_matrix
    named = {'chi2': [], 'chi3': []}
    for name, material in REGISTRY.items():
        data = material.nonlinear
        if data is None:
            continue
        optical = material.optical or {}
        if data.chi2 is not None:
            named['chi2'].append(name)
            text = _refusal(voigt_matrix, data.chi2.crystal_class, data.chi2.coefficients)
            if text is not None:
                violations.append(f'{name}: {text}')
            largest = max(abs(value) for value in data.chi2.coefficients.values())
            if not (1e-13 < largest < 1e-9 and 0.2e-6 < data.chi2.wavelength < 20e-6):
                violations.append(f'{name}: implausible d {largest} m/V or wavelength {data.chi2.wavelength} m')
            axes = _extraordinary_axes(material, optical)
            if (data.chi2.optic_axis or None) != (axes[0] if axes else None):
                violations.append(f'{name}: optic axis {data.chi2.optic_axis!r}, permittivity set along {axes}')
        if data.chi3 is not None:
            named['chi3'].append(name)
            chi3 = data.chi3
            if not (1e-21 < chi3.n2 < 1e-16 and chi3.tpa_beta < 1e-9 and 0.2e-6 < chi3.wavelength < 20e-6):
                violations.append(f'{name}: implausible Kerr data {chi3}')
            if not material.em and abs(chi3.index / math.sqrt(optical['eps_r']) - 1.0) > 0.05:
                violations.append(f"{name}: Kerr index {chi3.index} far from the entry's {optical['eps_r'] ** 0.5:.4g}")
    return named


def _errors(spec, registry):
    from ...model.validate import validate
    return [issue.message for issue in validate(spec, registry) if issue.level == 'error']


def _check_library_data(results):
    from ...materials import REGISTRY
    from ...model.builder import build
    from ...model.schema import get_registry
    from ..em.library_nonlinear import with_library_kerr
    from .definition import chi2_tensor
    from .tensors import chi3_isotropic, chi3_from_n2_beta
    registry = get_registry()
    violations = []
    named = _library_entries(violations)

    # 1. the values reach the media of a build (each of its own slab)
    second = ('chi2_medium', ['nl_slab'], {'crystal_class': 'material'})
    third = ('chi3_medium', ['kerr_slab'], {'strength': 'material'})
    valid = _library_spec({'second': second, 'third': third})
    found = _errors(valid, registry)
    if found:
        violations.append(f'the valid model has errors: {found}')
    niobate, wafer = REGISTRY['lithium_niobate_z_cut'].nonlinear.chi2, REGISTRY['silicon'].nonlinear.chi3
    session = build(valid, registry, log=lambda level, message: None)
    try:
        media = {medium.name: medium for medium in session.sim.physics[valid.physics[0].name].media}
        expected = {
            'second': chi2_tensor({'crystal_class': '3m', 'd15': niobate.coefficients['d31'], 'orientation': 'z_cut',
                                   **niobate.coefficients}),
            'third': chi3_isotropic(chi3_from_n2_beta(wafer.n2, wafer.tpa_beta, 1.0,
                                                      2.0 * math.pi * C0 / wafer.wavelength))}
        deviation = max(float(np.max(np.abs(media[name].tensor - tensor)) / np.max(np.abs(tensor)))
                        for name, tensor in expected.items())
    finally:
        session.close()

    # 2. refusals, and the overridable ones as warnings with model_check 'warning'
    refused = {   # what: (features, text of the error, overridable)
        'no second-order data': ({'m': ('chi2_medium', ['kerr_slab'], {'crystal_class': 'material'})},
                                 'no second-order coefficients', False),
        'two materials': ({'m': ('chi3_medium', ['nl_slab', 'kerr_slab'], {'strength': 'material'}), 'second': second},
                          'several library materials', False),
        'no library entry': ({'m': ('chi3_medium', ['all'], {'strength': 'material'}), 'second': second},
                             'without a library entry', False),
        'general tensor without a table': ({'m': ('chi3_medium', ['kerr_slab'], {
            'strength': 'material', 'tensor': 'general'}), 'second': second}, 'chi3_ratios', False),
        'c axis off the optic axis': ({'m': ('chi2_medium', ['nl_slab'], {
            'crystal_class': 'material', 'orientation': 'x_cut'})}, 'optic axis', True)}
    cases = {what: (_library_spec(features), text, overridable)
             for what, (features, text, overridable) in refused.items()}
    beyond = _library_spec({'second': second, 'third': third})   # GaAs data at 2 um, pump beyond the two-photon edge
    beyond.materials[-1].library = 'gallium_arsenide'
    cases['two-photon edge'] = (beyond, 'two-photon edge', True)
    for what, (spec, text, overridable) in cases.items():
        if not any(text in message for message in _errors(spec, registry)):
            violations.append(f'accepted: {what}')
        if overridable:
            spec.solver_defaults.model_check = 'warning'
            if any(text in message for message in _errors(spec, registry)):
                violations.append(f'not overridable: {what}')

    # 3. the scalar time-domain media take n2 and tpa_beta of the same entry; given values stay untouched
    values = {'kerr_data': 'material', 'n2': 0.0, 'tpa_beta': 0.0, 'd_eff': 1e-12}
    if with_library_kerr(valid, ['kerr_slab'], values) != {**values, 'n2': wafer.n2, 'tpa_beta': wafer.tpa_beta}:
        violations.append('nonlinear_medium: the library values did not replace n2 / tpa_beta alone')
    given = {**values, 'kerr_data': 'values'}
    if with_library_kerr(valid, ['kerr_slab'], given) is not given:
        violations.append('nonlinear_medium: given values were changed')
    return _result(violations, {'materials': named, 'tensor_deviation': deviation}, deviation, _TOLERANCE)


LIBRARY_SELFTESTS = (
    SelfTestCase(
        name='nlfd_crystal_classes',
        label='Nonlinear FDFD: crystal classes of KDP and gallium selenide',
        description='CPU check of the classes -42m and -6m2 of physics/nlfd/tensors.py: the tensor is unchanged by the '
                    'generators of its point group, the group leaves exactly as many free coefficients as the class '
                    'has, and the effective coefficients of ordinary and extraordinary waves equal the published '
                    'forms (-42m: d36 sin(theta) sin(2 phi), (d14 + d36) / 2 sin(2 theta) cos(2 phi); -6m2: d22 '
                    'cos(theta) sin(3 phi), d22 cos(theta)^2 cos(3 phi)). error = largest deviation + failed checks; '
                    'tolerance 1e-12 (uncalibrated round-off bound).',
        specs=lambda: {}, check=_check_crystal_classes),
    SelfTestCase(
        name='nlfd_general_chi3',
        label='Nonlinear FDFD: general third-order tensor',
        description='CPU check of the chi3 component table: the rows of an isotropic and of a cubic tensor (named by '
                    'any order of the last three indices) give the tensors of those forms, Kerr and two-photon ratios '
                    'act on their own part, and contradicting permutations, wrong indices, gain and a missing table '
                    'are refused. error = largest relative deviation + failed checks; tolerance 1e-12 (uncalibrated '
                    'round-off bound).',
        specs=lambda: {}, check=_check_general_chi3),
    SelfTestCase(
        name='nlfd_library_data',
        label='Nonlinear media with data of the material library',
        description='CPU check without a solve: every library entry with nonlinear data has a known crystal class, '
                    'plausible sizes, the index and the optic axis of its optical data; a model with lithium niobate '
                    'and silicon slabs that asks for the library data is valid and its build holds the tensors of '
                    'those values; a material without data, several materials, a crystal axis off the optic axis and '
                    'a pump beyond the two-photon edge are refused (the last two overridable). error = largest '
                    'relative tensor deviation + failed checks; tolerance 1e-12 (uncalibrated round-off bound).',
        specs=lambda: {}, check=_check_library_data),
)
