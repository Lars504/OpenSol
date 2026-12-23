"""Strain-optic coupling in 3D (solid_em_strain_optic_3d), CPU: the tensor law against a direct contraction, strained
blocks whose permittivity is read from the optical physics against closed forms, layers across two meshes, and the
warnings and refusals."""
import math
from types import SimpleNamespace

import numpy as np

from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH
from ..model.schema import FREQUENCY_DOMAIN_STUDY, STATIONARY_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, cpu_defaults, no_runs
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, StudySpec)

_COUPLING = 'solid_em_strain_optic_3d'    # = definitions_strain_optic3d (it imports this module lazily)
_SOLID, _EM = 'solid', 'em'
_SOLID_TYPE = 'solid_mechanics_3d'
_WAVELENGTH = 1.55e-6
_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))   # Voigt order xx, yy, zz, yz, xz, xy
_LAW_TOLERANCE = 1e-12                    # float64 sums of ~100 terms
_FLOAT32_TOLERANCE = 1e-6                 # a sum of up to 18 float32 products, relative to the largest entry

# ---- tensor law ----
_ANGLES = ((0.0, 0.0, 0.0), (45.0, 0.0, 0.0), (20.0, 35.0, 50.0))   # Euler angles [deg]
_CUBIC = (-0.094, 0.017, 0.05)            # p11, p12, p44: no material's, strongly anisotropic (p11 - p12 - 2 p44)
_N_STRAINS = 5
_SEED = 7

# ---- strained block: a 0.6 um cube of 3 x 3 x 3 cells (162 tetrahedra), closed PEC box ----
_BOX = 0.6e-6
_STRESS = 1e9                             # Pa: strain ~1.4e-2, so that float32 permittivities resolve the change
_GLASS = {'youngs_modulus': 70e9, 'poisson_ratio': 0.17, 'photoelastic_p11': 0.121, 'photoelastic_p12': 0.27}
_GLASS_INDEX = 1.45
_CRYSTAL = {'youngs_modulus': 165e9, 'poisson_ratio': 0.22, 'photoelastic_p11': _CUBIC[0],
            'photoelastic_p12': _CUBIC[1], 'photoelastic_p44': _CUBIC[2]}
_CRYSTAL_INDEX = 3.476
_ALPHA, _HEATING = 5e-6, 500.0            # 1/K, K: free strain 2.5e-3
# float32 permittivity (6e-8 relative) over a relative change of ~1e-3 to ~1e-2: ~1e-4 at worst
_CHANGE_TOLERANCE = 5e-4
_UNCHANGED_TOLERANCE = 5e-7               # relative permittivity: float32 round-off of strain - alpha dT is ~1e-10
_ZERO_SHEAR = 1e-6                        # off-diagonal permittivity without shear strain (round-off of the solve)

# ---- two layers across two meshes: 0.4 x 0.8 x 0.4 um, tetrahedra from 0.2 um cubes, em_eme_3d on 0.08 um cells ----
_LAYER_SIZE = (0.4e-6, 0.8e-6, 0.4e-6)
_LAYER_TOP = 0.442e-6                     # the solid meshes the interface at 0.4 um, the optics at 0.48 um
_LAYER_SOLID_CELL, _LAYER_EM_CELL = 0.2e-6, 0.08e-6
_LAYERS = {'lower': (1.45, {'youngs_modulus': 70e9, 'poisson_ratio': 0.0, 'alpha': 5e-6, 'photoelastic_p11': 0.121,
                            'photoelastic_p12': 0.27}),
           'upper': (2.0, {'youngs_modulus': 160e9, 'poisson_ratio': 0.0, 'alpha': 2e-5, 'photoelastic_p11': -0.05,
                           'photoelastic_p12': 0.2})}
_LAYER_HEATING = 400.0                    # K


# ---- closed forms ----
def _cubic_tensor(p11, p12, p44):
    """(3, 3, 3, 3) p of a cubic crystal in its own axes, entry by entry."""
    tensor = np.zeros((3, 3, 3, 3))
    for a in range(3):
        tensor[a, a, a, a] = p11
        for b in range(3):
            if a != b:
                tensor[a, a, b, b] = p12
                tensor[a, b, a, b] = tensor[a, b, b, a] = p44
    return tensor


def _turned(tensor, rotation):
    """The tensor in model axes; rows of rotation = model axes in crystal axes."""
    return np.einsum('ia,jb,kc,ld,abcd->ijkl', rotation, rotation, rotation, rotation, tensor)


def _permittivity(n0, impermeability):
    """(3, 3) expected permittivity: (n0 - n0^3 dB_ii / 2)^2 on the diagonal, -n0^4 dB_ij off it."""
    eps = -n0 ** 4 * np.asarray(impermeability, dtype=np.float64)
    np.fill_diagonal(eps, (n0 - 0.5 * n0 ** 3 * np.diagonal(impermeability)) ** 2)
    return eps


# ---- strain_optic_3d_tensor ----
def _solid_stand_in(strain, n_solves=1, **attributes):
    """Solid stand-in showing the float64 (k, 3, 3) elastic strain; attributes: _shows_mode, initial strain."""
    names = {'xx': (0, 0), 'yy': (1, 1), 'zz': (2, 2), 'yz': (1, 2), 'xz': (0, 2), 'xy': (0, 1)}
    fields = {f'elastic_strain_{name}': strain[:, i, j].astype(np.float32) for name, (i, j) in names.items() if i == j}
    fields.update({f'strain_{name}': strain[:, i, j].astype(np.float32) for name, (i, j) in names.items() if i != j})
    return SimpleNamespace(state=lambda: fields, n_solves=n_solves, **attributes)


def _materials_stand_in(count, p11, p12, p44=None):
    """MaterialGrid stand-in of `count` cells with uniform photoelastic coefficients."""
    values = {'photoelastic_p11': p11, 'photoelastic_p12': p12}
    if p44 is not None:
        values['photoelastic_p44'] = p44
    return SimpleNamespace(property_names=lambda: tuple(values),
                           **{name: np.full(count, value, dtype=np.float32) for name, value in values.items()})


def _change(solid, materials, count, rotation, crystals=(), keeps_shear=True, check=None):
    from ..core.model_check import STRICT
    from ..physics.mechanics.strain_optic3d import StrainOpticChange3D
    cells = np.arange(count)
    return StrainOpticChange3D('stress', solid, materials, np, cells, cells, rotation, crystals, keeps_shear,
                               check or STRICT)


def _check_tensor(_results_by_name):
    from ..materials.crystal_tensors import substrate_rotation
    from ..physics.mechanics.strain_optic3d import (cubic_photoelastic_basis, strain_optic_coefficients,
                                                    stress_optic_coefficients)
    checks = SubChecks()
    rng = np.random.default_rng(_SEED)
    strain = 1e-3 * rng.uniform(-1.0, 1.0, (_N_STRAINS, 3, 3))
    strain = 0.5 * (strain + strain.transpose(0, 2, 1))
    isotropic = (_CUBIC[0], _CUBIC[1], 0.5 * (_CUBIC[0] - _CUBIC[1]))
    for number, angles in enumerate(_ANGLES):
        rotation = np.asarray(substrate_rotation(*angles), dtype=np.float64)
        tensor = _turned(_cubic_tensor(*_CUBIC), rotation)
        voigt = np.array([[tensor[i, j, k, m] for k, m in _PAIRS] for i, j in _PAIRS])
        measured = np.tensordot(_CUBIC, cubic_photoelastic_basis(rotation), axes=1)
        checks.add_error(f'voigt_{number}', np.abs(measured - voigt).max() / np.abs(voigt).max(), _LAW_TOLERANCE)
        expected = np.einsum('ijkl,ckl->cij', tensor, strain)
        scale = np.abs(expected).max()
        same = np.einsum('ijkl,ckl->cij', _cubic_tensor(*isotropic), strain)   # isotropic: no rotation enters
        runs = {'cubic': (_materials_stand_in(_N_STRAINS, *_CUBIC), (), expected),
                'unset_p44': (_materials_stand_in(_N_STRAINS, *_CUBIC[:2]), (), same),
                'nan_p44': (_materials_stand_in(_N_STRAINS, *_CUBIC[:2], float('nan')), (), same),
                # the crystal entry's own tensor replaces the law on its cells (here all of them)
                'entry': (_materials_stand_in(_N_STRAINS, 0.0, 0.0), ((np.arange(_N_STRAINS), voigt),), expected)}
        for name, (materials, crystals, wanted) in runs.items():
            change = _change(_solid_stand_in(strain), materials, _N_STRAINS, rotation, crystals)
            for row, (i, j) in enumerate(_PAIRS):
                checks.add_error(f'{name}_{number}_{row}', np.abs(change.row(row) - wanted[:, i, j]).max() / scale,
                                 _FLOAT32_TOLERANCE)
    # the strain that holds an initial stress adds to the elastic strain (Voigt, engineering shear)
    initial = np.array([[tensor_[i, j] * (1.0 if i == j else 2.0) for i, j in _PAIRS] for tensor_ in strain])
    held = _change(_solid_stand_in(np.zeros_like(strain), initial_elastic_strain=lambda: initial),
                   _materials_stand_in(_N_STRAINS, *_CUBIC), _N_STRAINS, rotation)
    checks.add_error('initial_strain', max(np.abs(held.row(row) - expected[:, i, j]).max() / scale
                                           for row, (i, j) in enumerate(_PAIRS)), _FLOAT32_TOLERANCE)
    # a row read alone leaves the others behind: after another solve they are not served
    solid = _solid_stand_in(strain)
    stale = _change(solid, _materials_stand_in(_N_STRAINS, *_CUBIC), _N_STRAINS, rotation)
    stale.row(1)
    solid.n_solves, solid.state = 2, _solid_stand_in(2.0 * strain).state
    checks.add_error('new_solve', np.abs(stale.row(0) - 2.0 * expected[:, 0, 0]).max() / scale, _FLOAT32_TOLERANCE)
    # C1, C2 <-> p11, p12: uniaxial stress s gives dn along it = -C1 s, across it = -C2 s
    young, poisson = _GLASS['youngs_modulus'], _GLASS['poisson_ratio']
    p11, p12 = _GLASS['photoelastic_p11'], _GLASS['photoelastic_p12']
    c1, c2 = stress_optic_coefficients(p11, p12, _GLASS_INDEX, young, poisson)
    half = 0.5 * _GLASS_INDEX ** 3 / young
    checks.add_relative('c1', c1, half * (p11 - 2.0 * poisson * p12), _LAW_TOLERANCE)
    checks.add_relative('c2', c2, half * (p12 * (1.0 - poisson) - poisson * p11), _LAW_TOLERANCE)
    for name, value, wanted in zip(('p11', 'p12'), strain_optic_coefficients(c1, c2, _GLASS_INDEX, young, poisson),
                                   (p11, p12)):
        checks.add_relative(f'{name}_round_trip', value, wanted, _LAW_TOLERANCE)
    return checks.result()


# ---- strained blocks ----
def _block_spec(material, index, features, angles=None):
    """solid_mechanics_3d (P1) and em_fdfd_3d (PEC box, a one-cell current) on one builtin tetrahedron mesh, coupled."""
    cell = _BOX / 3.0
    walls = {f'bc_{axis}_{side}': 'pec' for axis in 'xyz' for side in ('lo', 'hi')}
    return ModelSpec(
        title='Self-test: strain-optic change of a block',
        domain=DomainSpec(size_x=_BOX, size_y=_BOX, size_z=_BOX),
        geometry=[GeometrySpec('jbox', 'box', {'x0': 0.0, 'y0': cell, 'z0': cell, 'x1': cell, 'y1': 2.0 * cell,
                                               'z1': 2.0 * cell})],
        materials=[MaterialSpec('block', properties={'eps_r': index ** 2, **material}, selection=['all'])],
        physics=[PhysicsSpec(_SOLID, _SOLID_TYPE, settings={'discretization': 'linear'}, features=features),
                 PhysicsSpec(_EM, 'em_fdfd_3d', settings={**walls, 'wavelength': _WAVELENGTH,
                                                          'discretization': 'linear'},
                             features=[FeatureSpec('src', 'volume_current', ['jbox'],
                                                   {'current_density_x': 0.0, 'current_density_y': 0.0,
                                                    'current_density_z': 1e9})])],
        couplings=[CouplingSpec('stress', _COUPLING, _SOLID, _EM, params=dict(
            zip(('euler_phi', 'euler_theta', 'euler_psi'), angles or (0.0, 0.0, 0.0))))],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin')],
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': [_WAVELENGTH]}))


def _supports(faces=('x_lo', 'y_lo', 'z_lo')):
    return [FeatureSpec(f'hold_{face}', 'roller', [face]) for face in faces]


def _pull():
    return FeatureSpec('pull', 'boundary_load', ['x_hi'], {'t_x': _STRESS, 't_y': 0.0, 't_z': 0.0})


def _run(spec, read):
    """read(solid solver, optical solver) after one study run of spec; RuntimeError with the study's message."""
    from ..model.study import RunControl, StudyFailed, run_study
    events = []
    session = run_study(spec, events.append, RunControl(live_results=False, keep_solutions=False))
    try:
        failed = [event.message for event in events if isinstance(event, StudyFailed)]
        if failed or session is None:
            raise RuntimeError(f"study failed: {failed[-1] if failed else 'no session'}")
        return read(session.sim.physics[_SOLID], session.sim.physics[_EM])
    finally:
        if session is not None:
            session.close()


def _read_tensor(solid, optics):
    """{(i, j): host (n_elements,) permittivity entry} of em_fdfd_3d and the shown strain_xx of the solid."""
    materials, shear = optics.domain.materials, optics.coupled_shear()
    entries = {(i, i): np.array(getattr(materials, name), dtype=np.float64)
               for i, name in enumerate(('eps_xx', 'eps_yy', 'eps_r'))}
    entries.update({pair: np.array(shear[name], dtype=np.float64)
                    for pair, name in (((0, 1), 'eps_xy'), ((0, 2), 'eps_xz'), ((1, 2), 'eps_yz'))})
    return entries, np.array(solid.state()['strain_xx'], dtype=np.float64)


def _uniaxial_strain(material):
    strain = _STRESS / material['youngs_modulus']
    return np.diag([strain, -material['poisson_ratio'] * strain, -material['poisson_ratio'] * strain])


def _add_entries(checks, name, entries, expected, index, tolerance):
    """Every element's permittivity entries against (3, 3) expected, relative to the largest expected change."""
    scale = np.abs(expected - index ** 2 * np.eye(3)).max()
    for (i, j), values in entries.items():
        checks.add_error(f"{name}_{'xyz'[i]}{'xyz'[j]}", np.abs(values - expected[i, j]).max() / scale, tolerance,
                         expected=float(expected[i, j]))


def _check_uniaxial(_results_by_name):
    from ..materials.crystal_tensors import substrate_rotation
    from ..physics.mechanics.strain_optic3d import stress_optic_coefficients
    checks = SubChecks()
    # isotropic glass: birefringence, both indices through C1 and C2, no off-diagonal entry
    entries, _ = _run(_block_spec(_GLASS, _GLASS_INDEX, [*_supports(), _pull()]), _read_tensor)
    young, poisson = _GLASS['youngs_modulus'], _GLASS['poisson_ratio']
    p11, p12 = _GLASS['photoelastic_p11'], _GLASS['photoelastic_p12']
    n_x, n_y, n_z = (np.sqrt(entries[i, i]) for i in range(3))
    birefringence = -0.5 * _GLASS_INDEX ** 3 * (p11 - p12) * (1.0 + poisson) * _STRESS / young
    c1, c2 = stress_optic_coefficients(p11, p12, _GLASS_INDEX, young, poisson)
    for name, measured, expected in (('n_x_minus_n_y', n_x - n_y, birefringence), ('n_x', n_x - _GLASS_INDEX,
                                                                                -c1 * _STRESS),
                                     ('n_y', n_y - _GLASS_INDEX, -c2 * _STRESS),
                                     ('n_z', n_z - _GLASS_INDEX, -c2 * _STRESS)):
        checks.add_error(name, np.abs(measured - expected).max() / abs(birefringence), _CHANGE_TOLERANCE,
                         value=float(np.mean(measured)), expected=expected)
    for (i, j), values in entries.items():
        if i != j:
            checks.add_bound(f"no_shear_{'xyz'[i]}{'xyz'[j]}", np.abs(values).max(), _ZERO_SHEAR)
    # a cubic crystal turned about three axes: normal strain alone gives all six entries
    angles = _ANGLES[2]
    entries, _ = _run(_block_spec(_CRYSTAL, _CRYSTAL_INDEX, [*_supports(), _pull()], angles), _read_tensor)
    tensor = _turned(_cubic_tensor(*_CUBIC), np.asarray(substrate_rotation(*angles), dtype=np.float64))
    expected = _permittivity(_CRYSTAL_INDEX, np.einsum('ijkl,kl->ij', tensor, _uniaxial_strain(_CRYSTAL)))
    _add_entries(checks, 'turned', entries, expected, _CRYSTAL_INDEX, _CHANGE_TOLERANCE)
    checks.add_bound('turned_shear_seen', min(abs(expected[0, 1]), abs(expected[0, 2]), abs(expected[1, 2])),
                     100.0 * _ZERO_SHEAR, at_least=True)
    return checks.result()


# ---- strain_optic_3d_free_expansion ----
def _check_expansion(_results_by_name):
    checks = SubChecks()
    material = {**_GLASS, 'alpha': _ALPHA}
    heating = FeatureSpec('heating', 'temperature_change', ['all'], {'delta_T': _HEATING})
    unstressed = _GLASS_INDEX ** 2
    entries, strain = _run(_block_spec(material, _GLASS_INDEX, [*_supports(), heating]), _read_tensor)
    checks.add_error('expands', np.abs(strain - _ALPHA * _HEATING).max() / (_ALPHA * _HEATING), 1e-5)
    for (i, j), values in entries.items():
        checks.add_error(f"free_{'xyz'[i]}{'xyz'[j]}", np.abs(values - unstressed * (i == j)).max() / unstressed,
                         _UNCHANGED_TOLERANCE)
    # held on every face: the elastic strain is -alpha dT in all directions
    faces = tuple(f'{axis}_{side}' for axis in 'xyz' for side in ('lo', 'hi'))
    p11, p12 = _GLASS['photoelastic_p11'], _GLASS['photoelastic_p12']
    entries, _ = _run(_block_spec(material, _GLASS_INDEX, [*_supports(faces), heating]), _read_tensor)
    held = _permittivity(_GLASS_INDEX, -(p11 + 2.0 * p12) * _ALPHA * _HEATING * np.eye(3))
    _add_entries(checks, 'held', entries, held, _GLASS_INDEX, _CHANGE_TOLERANCE)
    # an equal in-plane initial stress held on every face: no displacement, elastic strain C^-1 sigma_0
    film = {**_GLASS, 'initial_stress_xx': _STRESS, 'initial_stress_yy': _STRESS}
    entries, strain = _run(_block_spec(film, _GLASS_INDEX, _supports(faces)), _read_tensor)
    poisson = _GLASS['poisson_ratio']
    in_plane = (1.0 - poisson) * _STRESS / _GLASS['youngs_modulus']
    across = -2.0 * poisson * _STRESS / _GLASS['youngs_modulus']
    along = p11 * in_plane + p12 * (in_plane + across)
    film_eps = _permittivity(_GLASS_INDEX, np.diag([along, along, p11 * across + 2.0 * p12 * in_plane]))
    checks.add_bound('film_does_not_move', np.abs(strain).max(), 1e-6 * in_plane)
    _add_entries(checks, 'film', entries, film_eps, _GLASS_INDEX, _CHANGE_TOLERANCE)
    return checks.result()


# ---- strain_optic_3d_layers ----
def _layer_spec():
    """Two heated layers between rollers: solid on tetrahedra, em_eme_3d on a finer box grid, stationary."""
    size_x, size_y, size_z = _LAYER_SIZE
    walls = {f'bc_{axis}_{side}': 'pec' for axis in 'xy' for side in ('lo', 'hi')}
    materials = [MaterialSpec(name, properties={'eps_r': index ** 2, **properties},
                              selection=['all'] if name == 'upper' else ['lower_box'])
                 for name, (index, properties) in reversed(_LAYERS.items())]   # the box over the upper background
    return ModelSpec(
        title='Self-test: strain-optic change of two layers across two meshes',
        domain=DomainSpec(size_x=size_x, size_y=size_y, size_z=size_z),
        geometry=[GeometrySpec('lower_box', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': size_x, 'y1': _LAYER_TOP,
                                                    'z1': size_z})],
        materials=materials,
        physics=[PhysicsSpec(_SOLID, _SOLID_TYPE, settings={'discretization': 'linear'}, mesh='tetrahedra', features=[
                     *_supports(('x_lo', 'x_hi', 'y_lo', 'z_lo', 'z_hi')),
                     FeatureSpec('heating', 'temperature_change', ['all'], {'delta_T': _LAYER_HEATING})]),
                 PhysicsSpec(_EM, 'em_eme_3d', mesh='bricks',
                             settings={'wavelength': _WAVELENGTH, 'n_modes': 4, **walls},
                             features=[FeatureSpec('ports', 'eme_ports', params={'n_port_modes': 1})])],
        couplings=[CouplingSpec('stress', _COUPLING, _SOLID, _EM)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_LAYER_SOLID_CELL,
                         mesher='builtin'),
                MeshSpec(name='bricks', mode='uniform', dx=_LAYER_EM_CELL)],
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=STATIONARY_STUDY))


def _check_layers(_results_by_name):
    """poisson 0 and rollers on x and z: elastic strain -alpha dT along x and z, 0 along y, in each layer alone."""
    checks = SubChecks()
    entries, centres = _run(_layer_spec(), lambda solid, optics: (
        [np.array(getattr(optics.domain.materials, name), dtype=np.float64) for name in ('eps_xx', 'eps_yy', 'eps_r')],
        np.array(optics.domain.cell_centers()[1])))
    rows = {'lower': centres < _LAYER_TOP, 'upper': centres > _LAYER_TOP}
    checks.add('cells_beyond_the_solid_interface', bool(np.any((centres > 2 * _LAYER_SOLID_CELL) & rows['lower'])),
               value=centres.tolist())
    for name, (index, properties) in _LAYERS.items():
        strain = -properties['alpha'] * _LAYER_HEATING
        p11, p12 = properties['photoelastic_p11'], properties['photoelastic_p12']
        change = np.diag([(p11 + p12) * strain, 2.0 * p12 * strain, (p11 + p12) * strain])
        expected = np.diagonal(_permittivity(index, change))
        scale = np.abs(expected - index ** 2).max()
        for axis, values in enumerate(entries):
            checks.add_error(f"{name}_{'xyz'[axis]}", np.abs(values[:, rows[name]] - expected[axis]).max() / scale,
                             _CHANGE_TOLERANCE, expected=float(expected[axis]))
    return checks.result()


# ---- strain_optic_3d_rules ----
def _strain(diagonal, shear):
    """(1, 3, 3) uniaxial strain along x with a tensor shear strain xy."""
    strain = np.zeros((1, 3, 3))
    strain[0, 0, 0], strain[0, 0, 1], strain[0, 1, 0] = diagonal, shear, shear
    return strain


def _brick_domain(edges_y):
    """Tensor-domain stand-in: one unit cell along x and z, the edges along y."""
    edges = (np.array([0.0, 1.0]), np.asarray(edges_y, dtype=np.float64), np.array([0.0, 1.0]))
    shape = tuple(len(axis_edges) - 1 for axis_edges in edges)
    return SimpleNamespace(grid_kind=TENSOR_MESH, cell_edges=lambda: edges, materials=SimpleNamespace(shape=shape),
                           physical_window=lambda: tuple(slice(0, count) for count in shape))


def _check_rules(_results_by_name):
    from ..core.model_check import WARNING, ModelCheck
    from ..model.validate import validate
    from ..physics.em3d.fem_tensor3d import COUPLED_FACE_LIMIT, refuse_tensor_face, tensor_materials
    from ..physics.mechanics.strain_optic3d import (DROPPED_SHEAR_LIMIT, DROPPED_SHEAR_WARNING, map_cells)
    checks = SubChecks()
    # a diagonal target: p11 = 1, p12 = 0, isotropic p44 = 1/2 -> dB_xx = e_xx, dB_xy = p44 2 e_xy = e_xy
    rotation = np.eye(3)
    materials = _materials_stand_in(1, 1.0, 0.0)

    def dropped(share, level):
        reports = []
        check = ModelCheck(level, report=reports.append)
        rows = _change(_solid_stand_in(_strain(1e-3, share * 1e-3)), materials, 1, rotation, keeps_shear=False,
                       check=check)
        return float(rows.row(0)[0]), reports
    checks.add('small_shear_silent', not dropped(0.5 * DROPPED_SHEAR_WARNING, 'error')[1])
    checks.add('shear_warned', len(dropped(0.5 * DROPPED_SHEAR_LIMIT, 'error')[1]) == 1)
    checks.add_raises('large_shear_refused', lambda: dropped(2.0 * DROPPED_SHEAR_LIMIT, 'error'))
    value, reports = dropped(2.0 * DROPPED_SHEAR_LIMIT, WARNING)
    checks.add('override_keeps_the_diagonal', len(reports) == 1 and math.isclose(value, 1e-3, rel_tol=1e-6), value)
    # a vibration mode is no static strain
    reports = []
    shown = _change(_solid_stand_in(_strain(1e-3, 0.0), _shows_mode=True), materials, 1, rotation,
                    check=ModelCheck(report=reports.append))
    checks.add('mode_changes_nothing', shown.row(0) is None and len(reports) == 1)
    # cell map: material 1 below 0.44 on the target, below 0.4 on the source; material 3 has no source cell
    source, target = _brick_domain([0.0, 0.2, 0.4, 0.6]), _brick_domain([0.0, 0.1, 0.32, 0.42, 0.5, 0.6])
    mapped = map_cells(source, np.array([1, 1, 2]), target, np.array([1, 1, 1, 2, 3]), np.arange(5))
    checks.add('holding_cell_else_own_material', mapped.tolist() == [0, 1, 1, 2, -1], mapped.tolist())
    mapped = map_cells(source, np.array([1, 1, 2]), target, np.array([2, 1, 1, 1, 1]), np.arange(5))
    checks.add('nearest_cell_of_own_material', mapped.tolist() == [2, 1, 1, 1, 1], mapped.tolist())
    # port and far-field faces: coupled shear warns, above the limit it refuses; a drawn crystal always refuses
    for name, share, drawn, refused in (('small', 0.5, False, False), ('large', 2.0, False, True),
                                        ('drawn', 0.5, True, True)):
        shear = np.array([[share * COUPLED_FACE_LIMIT, 0.0, 0.0]])
        tensors = tensor_materials(shear if drawn else None, None, np.zeros(1, dtype=bool), None if drawn else shear)
        fem = SimpleNamespace(element_tensors=lambda omega, held=tensors: held,
                              element_materials=lambda omega: (np.ones((1, 3), dtype=complex), None, None))
        reports = []

        def judge(fem=fem, reports=reports):
            refuse_tensor_face(ModelCheck(report=reports.append), fem, np.array([0]), 1.0, 'port', key='port')
        if refused:
            checks.add_raises(f'{name}_face_shear_refused', judge)
        else:
            judge()
            checks.add(f'{name}_face_shear_warned', len(reports) == 1, reports)

    # validation
    def issues(change, level):
        spec = _block_spec(_CRYSTAL, _CRYSTAL_INDEX, [*_supports(), _pull()])
        change(spec)
        return [issue.message for issue in validate(spec)
                if issue.level == level and issue.path[:2] == ('coupling', 'stress')]

    def set_angle(spec, angle, mirror=True):
        spec.couplings[0].params['euler_phi'] = angle
        if mirror:
            spec.physics[1].settings['bc_y_lo'] = 'symmetric'
    found = issues(lambda spec: None, 'error')
    checks.add('model_accepted', not found, found)
    checks.add('mirror_with_turned_cube_refused', len(issues(lambda spec: set_angle(spec, 30.0), 'error')) == 1)
    checks.add('mirror_with_90_degrees_accepted', not issues(lambda spec: set_angle(spec, 90.0), 'error'))
    checks.add('turned_cube_without_mirror_accepted', not issues(lambda spec: set_angle(spec, 30.0, False), 'error'))

    def drop(*names):
        return lambda spec: [spec.materials[0].properties.pop(name) for name in names]
    found = issues(drop('photoelastic_p11', 'photoelastic_p12', 'photoelastic_p44'), 'warning')
    checks.add('no_photoelastic_data_warned', any('changes no index' in text for text in found), found)
    found = issues(drop('youngs_modulus', 'poisson_ratio'), 'warning')
    checks.add('no_stiffness_warned', any('no stiffness' in text for text in found), found)
    return checks.result()


STRAIN_OPTIC_3D_CASES = (
    SelfTestCase(
        name='strain_optic_3d_tensor', label='3D strain-optic law of a turned cubic crystal',
        description=(
            'CPU check without a model run: p_IJ of a cubic crystal at three orientations '
            f'against the rotated 3 x 3 x 3 x 3 tensor (to {_LAW_TOLERANCE:g}); Delta(1 / eps) of '
            f'{_N_STRAINS} random strains against the direct contraction p_ijkl e_kl (float32, to '
            f'{_FLOAT32_TOLERANCE:g}) for the cubic law, an unset p44 (isotropic at any angle), a crystal entry and a '
            'strain given as an initial one; no row of an older solve is served; the conversion between stress-optic '
            'and strain-optic coefficients and back.'),
        specs=no_runs, check=_check_tensor),
    SelfTestCase(
        name='strain_optic_3d_uniaxial', label='Stress birefringence of a pulled block (solid + em_fdfd_3d)',
        description=(
            f'A {_BOX * 1e6:g} um cube on 162 tetrahedra (cpu, linear elements), rollers on three faces, traction s = '
            f'{_STRESS:g} Pa on x_hi, solid_mechanics_3d coupled to em_fdfd_3d in a closed box; the permittivity is '
            'read from the optical physics. Glass: n_x - n_y = -n0^3 / 2 (p11 - p12)(1 + nu) s / E, n_x - n0 = -C1 s, '
            'n_y - n0 = n_z - n0 = -C2 s, no off-diagonal entry. A cubic crystal turned about three axes: '
            'all six entries against the direct contraction. Tolerance '
            f'{_CHANGE_TOLERANCE:g} of the change (float32 permittivity; the strain is exact in the element space).'),
        specs=no_runs, check=_check_uniaxial),
    SelfTestCase(
        name='strain_optic_3d_free_expansion', label='Thermal expansion and film stress in the 3D strain-optic change',
        description=(
            'The glass block of strain_optic_3d_uniaxial: heated and free to expand its permittivity stays (to '
            f'{_UNCHANGED_TOLERANCE:g}), although it is strained by alpha dT; heated and held on every face its '
            'elastic strain is -alpha dT; with an in-plane initial stress held on every face it does not move and '
            f'shows the index of the strain C^-1 sigma_0 (both to {_CHANGE_TOLERANCE:g} of the change).'),
        specs=no_runs, check=_check_expansion),
    SelfTestCase(
        name='strain_optic_3d_layers', label='3D strain-optic change of two layers across two meshes',
        description=(
            'Two heated layers (nu = 0, rollers on x and z, so the elastic strain is -alpha dT along x and z and 0 '
            'along y in each) with solid_mechanics_3d on tetrahedra and em_eme_3d on a box grid that places the '
            'interface one cell higher: every optical cell shows the strain of its own material, also the cells '
            f'where the solid mesh holds the other layer (to {_CHANGE_TOLERANCE:g} of the change).'),
        specs=no_runs, check=_check_layers),
    SelfTestCase(
        name='strain_optic_3d_rules', label='3D strain-optic coupling: warnings and refusals',
        description=(
            'CPU check without a model run: the shear part a diagonal permittivity drops is silent, warned or refused '
            'by its size, and the override keeps the diagonal; a shown vibration mode changes nothing; the cell map '
            'between two box grids; coupled shear at a port face; validation of mirror planes with a turned cubic '
            'crystal and of materials without photoelastic data or stiffness.'),
        specs=no_runs, check=_check_rules),
)
