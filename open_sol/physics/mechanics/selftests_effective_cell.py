"""Self-tests of effective_properties (definition3d.py registers them): layered cells of anisotropic materials against
the closed-form laminate for every choice at the open faces, two-phase and void cells against the exact identities of
their expansion and stiffness, the exported material read back, the model feature and its refusals."""
import copy
import json

import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, max_relative_error, no_runs
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_UM = 1e-6
_PHYSICS, _CELL = 'structure', 'cell'
_EXACT_TOLERANCE = 1e-6      # discrete solutions that are exact: float32 material values, round-off of the solves
_BALANCE_TOLERANCE = 1e-9    # mean stress against energy, C against its transpose: round-off of the solves
_CASES = {'periodic': ((True, True, True), 'uniform_traction'),
          'layer, uniform traction': ((True, True, False), 'uniform_traction'),
          'layer, uniform displacement': ((True, True, False), 'uniform_displacement')}
_ALPHAS = ('alpha_xx', 'alpha_yy', 'alpha_zz')


def _isotropic(youngs, poisson):
    """(6, 6) stiffness of the float32 constants the solver reads."""
    youngs, poisson = float32_value(youngs), float32_value(poisson)
    lame, shear = youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)), youngs / (2.0 * (1.0 + poisson))
    stiffness = np.diag([2.0 * shear] * 3 + [shear] * 3)
    stiffness[:3, :3] += lame
    return stiffness


def _anisotropic(youngs, seed):
    """(6, 6) positive definite stiffness without any symmetry: isotropic, nu 0.25, plus a random A A^T."""
    factor = np.random.default_rng(seed).uniform(-1.0, 1.0, (6, 6))
    stiffness = _isotropic(youngs, 0.25) + 0.1 * youngs * factor @ factor.T
    return np.vectorize(float32_value)(0.5 * (stiffness + stiffness.T))


def _entries(stiffness):
    return {f'c{i + 1}{j + 1}': float(stiffness[i, j]) for i in range(6) for j in range(i, 6)}


def _solved_cell(edges, materials, case):
    """EffectiveCell solved on a structured box mesh (P1, cpu); materials [(bool (elements,) of centroids, values)]."""
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import structured_box_mesh
    from .effective_cell import EffectiveCell
    from .solver_fem3d import SolidMechanicsFEMPhysics3D
    periodic, open_faces = _CASES[case]
    domain = TetrahedronDomain(structured_box_mesh(*edges), backend='cpu')
    physics = SolidMechanicsFEMPhysics3D(domain, order=1, periodic=periodic)
    names = {name: 0.0 for _, values in materials for name in values if name not in domain.materials.property_names()}
    domain.materials.add_properties(names)
    centroids = domain.mesh.centroids()
    for inside, values in materials:
        for name, value in values.items():
            domain.materials.assign(name, inside(centroids), value)
    cell = EffectiveCell(physics, _CELL, open_faces)
    physics.step()
    return cell


def _alphas(table):
    return np.array([table[f'alpha_{name}'] for name in ('xx', 'yy', 'zz', 'yz', 'xz', 'xy')])


# ---- effective_cell_laminate: layers across z; stresses zz, yz, xz are uniform, strains xx, yy, xy too
_LAYERS = ((0.4 * _UM, _anisotropic(100e9, 1), (3e-6, 7e-6, 5e-6), 2000.0),
           (0.6 * _UM, _anisotropic(30e9, 2), (20e-6, 11e-6, 16e-6), 5000.0))
_ACROSS, _ALONG = [2, 3, 4], [0, 1, 5]


def laminate_reference(shares, stiffnesses, thermal_stresses):
    """(C (6, 6), beta (6,)) of layers stacked along z: volume shares, stiffnesses and beta = C alpha."""
    pieces = []
    for share, stiffness, beta in zip(shares, stiffnesses, thermal_stresses):
        inverse = np.linalg.inv(stiffness[np.ix_(_ACROSS, _ACROSS)])
        coupling = inverse @ stiffness[np.ix_(_ACROSS, _ALONG)]
        pieces.append((share * inverse, share * coupling, share * inverse @ beta[_ACROSS],
                       share * (stiffness[np.ix_(_ALONG, _ALONG)] - stiffness[np.ix_(_ALONG, _ACROSS)] @ coupling),
                       share * (beta[_ALONG] - coupling.T @ beta[_ACROSS])))
    inverse, coupling, heated, along, thermal = (sum(parts) for parts in zip(*pieces))
    across = np.linalg.inv(inverse)
    stiffness, beta = np.zeros((6, 6)), np.zeros(6)
    stiffness[np.ix_(_ACROSS, _ACROSS)] = across
    stiffness[np.ix_(_ACROSS, _ALONG)] = across @ coupling
    stiffness[np.ix_(_ALONG, _ACROSS)] = (across @ coupling).T
    stiffness[np.ix_(_ALONG, _ALONG)] = along + coupling.T @ across @ coupling
    beta[_ACROSS] = across @ heated
    beta[_ALONG] = thermal + coupling.T @ beta[_ACROSS]
    return stiffness, beta


def _layer_values(stiffness, expansion, density):
    return {**_entries(stiffness), **dict(zip(_ALPHAS, expansion)), 'rho': density}


def _check_laminate(_):
    checks = SubChecks()
    height = sum(layer[0] for layer in _LAYERS)
    shares = [layer[0] / height for layer in _LAYERS]
    betas = [stiffness[:, :3] @ np.array([float32_value(value) for value in alpha])
             for _, stiffness, alpha, _ in _LAYERS]
    expected, beta = laminate_reference(shares, [layer[1] for layer in _LAYERS], betas)
    edges = [np.linspace(0.0, 0.5 * _UM, 3), np.linspace(0.0, 0.8 * _UM, 3), np.array([0.0, 0.5, 1.0]) * height]
    edges[2][1] = _LAYERS[0][0]
    lower, upper = _LAYERS
    materials = [(lambda at: at[:, 2] < lower[0], _layer_values(*lower[1:])),
                 (lambda at: at[:, 2] >= lower[0], _layer_values(*upper[1:]))]
    for case in _CASES:
        cell = _solved_cell(edges, materials, case)
        table = cell.result()
        checks.add_error(f'{case}: stiffness', max_relative_error(cell.stiffness, expected), _EXACT_TOLERANCE)
        checks.add_error(f'{case}: expansion', max_relative_error(_alphas(table), np.linalg.solve(expected, beta)),
                         _EXACT_TOLERANCE)
        checks.add_error(f'{case}: energy', table['energy_residual'], _BALANCE_TOLERANCE)
        checks.add_error(f'{case}: symmetry', table['symmetry_residual'], _BALANCE_TOLERANCE)
        checks.add_relative(f'{case}: density', table['rho'],
                            sum(share * layer[3] for share, layer in zip(shares, _LAYERS)), _EXACT_TOLERANCE)
        checks.add(f'{case}: warned that heating shears it', len(table['warnings']) == 1)
    # the exported material on a uniform cell is that material (expansion without its shears)
    properties = json.loads(table['export_text'])['properties']
    uniform = _solved_cell(edges, [(lambda at: np.ones(len(at), dtype=bool), properties)], 'periodic')
    checks.add_error('exported material: stiffness', max_relative_error(uniform.stiffness, expected), _EXACT_TOLERANCE)
    checks.add_error('exported material: expansion', max_relative_error(
        _alphas(uniform.result()), np.append(_alphas(table)[:3], np.zeros(3))), _EXACT_TOLERANCE)
    return checks.result()


# ---- effective_cell_inclusion: a block of another material in the middle of 3 x 3 x 3 cubes. With two materials there
# is a uniform stress s with S_1 s + alpha_1 = S_2 s + alpha_2: heated under it both strain alike, also on a mesh. So
# alpha - alpha_1 = (S - S_1) (S_2 - S_1)^-1 (alpha_2 - alpha_1) for the effective S, whatever the shape (Levin, 1967).
_MATRIX, _INCLUSION = (4e9, 0.35, 50e-6), (120e9, 0.3, 17e-6)     # E, nu, alpha
_EDGES = [np.linspace(0.0, 3.0 * _UM, 4)] * 3


def _middle(axes):
    return lambda at: np.all(np.abs(at[:, axes] - 1.5 * _UM) < 0.5 * _UM, axis=1)


def _isotropic_values(youngs, poisson, alpha):
    return {'youngs_modulus': youngs, 'poisson_ratio': poisson, **{name: alpha for name in _ALPHAS}}


def _check_inclusion(_):
    checks, stiffness = SubChecks(), {}
    materials = [(lambda at: np.ones(len(at), dtype=bool), _isotropic_values(*_MATRIX)),
                 (_middle([0, 1, 2]), _isotropic_values(*_INCLUSION))]
    compliance = [np.linalg.inv(_isotropic(*phase[:2])) for phase in (_MATRIX, _INCLUSION)]
    first, second = (float32_value(phase[2]) * np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
                     for phase in (_MATRIX, _INCLUSION))
    for case in _CASES:
        cell = _solved_cell(_EDGES, materials, case)
        table = cell.result()
        stiffness[case] = cell.stiffness
        exact = first + (np.linalg.inv(cell.stiffness) - compliance[0]) @ np.linalg.solve(compliance[1] - compliance[0],
                                                                                         second - first)
        checks.add_error(f'{case}: expansion', max_relative_error(_alphas(table), exact), _EXACT_TOLERANCE)
        checks.add_error(f'{case}: energy', table['energy_residual'], _BALANCE_TOLERANCE)
        checks.add_error(f'{case}: symmetry', table['symmetry_residual'], _BALANCE_TOLERANCE)

    def smallest(difference):
        return float(np.linalg.eigvalsh(difference)[0]) / float(np.abs(cell.voigt).max())
    order = [cell.reuss, *(stiffness[case] for case in ('layer, uniform traction', 'periodic',
                                                        'layer, uniform displacement')), cell.voigt]
    for name, soft, stiff in zip(('Reuss < traction', 'traction < periodic', 'periodic < displacement',
                                  'displacement < Voigt'), order, order[1:]):
        checks.add_bound(name, smallest(stiff - soft), -_BALANCE_TOLERANCE, at_least=True)
    checks.add_bound('the open faces matter', max_relative_error(order[3], order[1]), 1e-3, at_least=True)
    # a pillar (nu = 0) in a void between plates: uniaxial stress along it (across it only its ends resist the plates);
    # between free faces it turns
    alone = [(_middle([0, 1]), _isotropic_values(_INCLUSION[0], 0.0, _INCLUSION[2]))]
    pillar = _solved_cell(_EDGES, alone, 'layer, uniform displacement')
    table = pillar.result()
    checks.add_relative('pillar: c33 = E / 9', table['c33'], float32_value(_INCLUSION[0]) / 9.0, _EXACT_TOLERANCE)
    checks.add_raises('pillar: free to turn', lambda: _solved_cell(_EDGES, alone, 'layer, uniform traction'))
    # a plate across x, two cells thick, on one periodic face opposite a void or cut in two by it: plane stress
    youngs, poisson = (float32_value(value) for value in _INCLUSION[:2])
    for name, inside in (('opposite a void', lambda at: at[:, 0] > _UM),
                         ('cut by the face', lambda at: np.abs(at[:, 0] - 1.5 * _UM) > 0.5 * _UM)):
        plate = _solved_cell(_EDGES, [(inside, _isotropic_values(*_INCLUSION))], 'periodic').stiffness
        exact = np.zeros((6, 6))
        exact[1:3, 1:3] = 2.0 / 3.0 * youngs / (1.0 - poisson ** 2) * np.array([[1.0, poisson], [poisson, 1.0]])
        exact[3, 3] = youngs / (3.0 * (1.0 + poisson))
        checks.add_error(f'plate {name}', max_relative_error(plate, exact), _EXACT_TOLERANCE)
    checks.add('pillar: lower bound 0', not pillar.reuss.any())
    # sheets (nu = 0) with voids between them: plane stress along them, nothing across
    sheets = _solved_cell(_EDGES, [(_middle([2]), alone[0][1])], 'periodic').result()
    checks.add_relative('sheets: c11 = E / 3', sheets['c11'], float32_value(_INCLUSION[0]) / 3.0, _EXACT_TOLERANCE)
    checks.add_error('sheets: no stiffness across', max(abs(sheets[name]) for name in ('c33', 'c44', 'c55'))
                     / sheets['c11'], _EXACT_TOLERANCE)
    checks.add('sheets: no material file, warned', 'export_text' not in sheets and bool(sheets['warnings'])
               and np.isnan(sheets['alpha_xx']))
    return checks.result()


# ---- effective_cell_model: two isotropic layers through the model, and the refusals
_MODEL_LAYERS = {'metal': (0.0, _UM, 110e9, 0.34, 17e-6), 'oxide': (_UM, 2.0 * _UM, 70e9, 0.17, 0.5e-6)}


def _model():
    size = 2.0 * _UM
    return ModelSpec(
        title='Self-test: effective material of two layers', domain=DomainSpec(size_x=size, size_y=size, size_z=size),
        geometry=[*(GeometrySpec(name, 'box', {'x0': 0.0, 'x1': size, 'y0': 0.0, 'y1': size, 'z0': low, 'z1': high})
                    for name, (low, high, *_) in _MODEL_LAYERS.items()),
                  GeometrySpec('node', 'point', {'x': 0.5 * size, 'y': 0.5 * size, 'z': 0.5 * _UM})],
        materials=[MaterialSpec(f'{name}_material', properties={
            'youngs_modulus': youngs, 'poisson_ratio': poisson, 'alpha': alpha}, selection=[name])
            for name, (_, _, youngs, poisson, alpha) in _MODEL_LAYERS.items()],
        physics=[PhysicsSpec(_PHYSICS, 'solid_mechanics_3d', settings={
            'discretization': 'linear', 'periodic_x': True, 'periodic_y': True},
            features=[FeatureSpec(_CELL, 'effective_properties', [], {'shown_strain': 'zz', 'shown_amount': 1e-3}),
                      FeatureSpec('lower_strain', 'solid_probe', ['node'], {'component': 'strain_zz'})])],
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH, mode='uniform', dx=0.5 * _UM, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))


def _rules():
    """{name: (spec, words of the expected error or None)}."""
    base = _model()

    def changed(*features, study=None, **settings):
        spec = copy.deepcopy(base)
        spec.physics[0].features += features
        spec.physics[0].settings.update(settings)
        if study is not None:
            spec.study = study
        return spec
    without = changed()
    del without.physics[0].features[0]
    return {
        'the model itself': (changed(), None),
        'periodic along every axis': (changed(periodic_z=True), None),
        'periodic along one axis': (changed(periodic_y=False), 'repeats along every axis'),
        'a support': (changed(FeatureSpec('hold', 'fixed', ['z_lo'])), 'not available with fixed'),
        'a load': (changed(FeatureSpec('hot', 'temperature_change', ['metal'], {'delta_T': 1.0})),
                   'not available with temperature_change'),
        'a Bloch phase': (changed(bloch_kx=1e5), 'bloch_kx'),
        'piezoelectric': (changed(piezoelectric=True), 'not available with piezoelectric'),
        'modes': (changed(study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 2})),
                  'is solved in a stationary'),
        'a cell without the feature': (without, 'effective_properties feature')}


def _check_model(results_by_name):
    from ...model.validate import validate
    checks = SubChecks()
    table = results_by_name['layers'].result(_PHYSICS, _CELL)
    stiffnesses = [_isotropic(youngs, poisson) for _, _, youngs, poisson, _ in _MODEL_LAYERS.values()]
    betas = [stiffness[:, :3].sum(axis=1) * float32_value(layer[4])
             for stiffness, layer in zip(stiffnesses, _MODEL_LAYERS.values())]
    expected, beta = laminate_reference([0.5, 0.5], stiffnesses, betas)
    checks.add_error('stiffness', max_relative_error(np.array(table['stiffness']), expected), _EXACT_TOLERANCE)
    checks.add_error('expansion', max_relative_error(_alphas(table), np.linalg.solve(expected, beta)), _EXACT_TOLERANCE)
    compliance = np.linalg.inv(expected)
    checks.add_relative("Young's modulus along x", table['youngs_modulus_x'], 1.0 / compliance[0, 0], _EXACT_TOLERANCE)
    checks.add_relative("Poisson's ratio xz", table['poisson_ratio_xz'], -compliance[2, 0] / compliance[0, 0],
                        _EXACT_TOLERANCE)
    # the shown load case: sigma_zz is uniform, so the lower layer strains by c33 / c33_metal of the mean
    strain = results_by_name['layers'].result(_PHYSICS, 'lower_strain')['values'][-1]
    checks.add_relative('shown strain in the lower layer', strain, 1e-3 * expected[2, 2] / stiffnesses[0][2, 2],
                        _EXACT_TOLERANCE)
    for name, (spec, phrase) in _rules().items():
        found = [issue.message for issue in validate(spec) if issue.level == 'error']
        if phrase is None:
            checks.add(name, not found, found=found[:2])
        else:
            checks.add(name, any(phrase in message for message in found), found=found[:2])
    return checks.result()


EFFECTIVE_CELL_CASES = (
    SelfTestCase(
        name='effective_cell_laminate', label='Effective material: layers of anisotropic materials',
        description=('Two layers without any material symmetry (P1 tetrahedra): all 21 stiffness entries, expansion '
                     'and density against the closed-form laminate, for a cell periodic along every axis and for a '
                     f'layer with either choice at its open faces, exact on any mesh ({_EXACT_TOLERANCE:g}); strain '
                     'energy against mean stress; the exported material on a uniform cell gives itself back.'),
        specs=no_runs, check=_check_laminate, max_wall_time=60.0),
    SelfTestCase(
        name='effective_cell_inclusion', label='Effective material: inclusion and pillar',
        description=('A stiff block in a soft matrix: the expansion follows exactly from the stiffness (two-phase '
                     'identity of Levin), and the stiffness rises from the Reuss average over uniform traction, '
                     'periodic and uniform displacement to the Voigt average. A pillar in a void: c33 = E times its '
                     'share; refused where it can turn. A plate on a periodic face opposite a void, or cut in two by '
                     'the face: its plane-stress stiffness. Sheets with voids between them: no stiffness across, no '
                     'material file.'),
        specs=no_runs, check=_check_inclusion, max_wall_time=60.0),
    SelfTestCase(
        name='effective_cell_model', label='Effective material: model feature and refusals',
        description=('Two isotropic layers through the feature effective_properties: stiffness, expansion, engineering '
                     'constants and the strain of the shown load case against the closed form; validation of supports, '
                     'loads, axes, settings and studies a unit cell does not take.'),
        specs=lambda: {'layers': _model()}, check=_check_model, max_wall_time=60.0),
)
