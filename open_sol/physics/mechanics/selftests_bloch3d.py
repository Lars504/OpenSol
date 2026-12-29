"""Bloch / Floquet unit cells of solid_mechanics_3d on tetrahedra: the reduced pencil
identities on a two-material slab cell (CPU, no model), bulk bands of all-periodic cells against the Christoffel
equation (isotropic, rotated LN, a k = 0 cell with its rigid modes dropped), the piezoelectrically stiffened LN bands,
gmsh periodic surfaces (skipped without gmsh), the 'solid_bloch_band_diagram_3d' template and the mode_shapes result of
its cell. definition3d registers them."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import EPS0, TETRAHEDRON_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, SelfTestCase
from ...model.selftest_helpers import float32_value, lithium_niobate_entry, scaled_worst_result, worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, ParameterSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec, SweepSpec)
from .selftests import _elastic, _lame

# definition3d imports this module for its template: the sibling 3D selftests modules load inside the checks only
UM = 1e-6
_SOLID = 'solid'
_TABLE = 'bands'
_EULER = [31.0, 47.0, 73.0]   # deg: lithium niobate with every c, e and eps entry non-zero
_CHRISTOFFEL_X = [0, 5, 4]    # Voigt columns (xx, xy, xz) of the displacement components along a wave on x


# ---- solid_fem3d_bloch_operator: the reduced pencil of a two-material slab cell (CPU, no model) ----
# Cell 0.5 x 0.25 x 0.25 um of 0.125 um Kuhn cubes (P2), periodic along x: isotropic material A (E 100 GPa, nu 0.3, rho
# 2000) on the first half of the period, the rotated LN of _EULER on the second; Fixed on y_lo, rollers on z_lo / z_hi.
# Items: P^H K P Hermitian to round-off at k = 0.3 pi / a; the bands at k and k + 2 pi / a equal; zone folding: the
# cell's bands at k = 0 and k = pi / a (real phase -1) together are the two-period supercell's bands at k = 0; the cell
# shifted by a / 4 (one cube, the slabs wrapped) has the same bands. Rigid check on rollers y / z only: at k = 0 the
# slide along x is refused (allowed: counted, 1 motion), at k != 0 none is left.
_CELL_PERIOD = 0.5 * UM
_CELL_STEP = 0.125 * UM
_CELL_SIDE = 0.25 * UM
_CELL_MODES = 6
_CELL_K = 0.3 * math.pi / _CELL_PERIOD
_CELL_A = (100e9, 0.3, 2000.0)
_HERMITIAN_TOLERANCE = 1e-12   # relative to the largest entry (round-off of P^H K P)
_BAND_TOLERANCE = 1e-8         # relative frequency between equal discrete problems (ARPACK at machine tolerance)
_CELL_HOLDS = [('y_lo', {'u_x': 0.0, 'u_y': 0.0, 'u_z': 0.0}), ('z_lo', {'u_z': 0.0}), ('z_hi', {'u_z': 0.0})]
_ROLLER_HOLDS = [('y_lo', {'u_y': 0.0}), ('y_hi', {'u_y': 0.0}), ('z_lo', {'u_z': 0.0}), ('z_hi', {'u_z': 0.0})]


def _cell_system(periods, shift_cubes, holds, wavenumber, rigid_allowed=False):
    """(assembled ElasticFEMSystem3D with its BlochCell3D, consistent mass CSR) of `periods` repeats of the slab cell
    (material A where the centroid lies in the first half of a period after a shift by shift_cubes cubes)."""
    from ...fem.elasticity3d import isotropic_matrix_3d
    from ...fem.mesh3d import structured_box_mesh
    from ...materials.crystal_tensors import full_crystal
    from .bloch3d import bloch_cell_3d
    from .system_fem3d import ElasticFEMSystem3D
    edges_x = np.linspace(0.0, periods * _CELL_PERIOD, int(round(periods * _CELL_PERIOD / _CELL_STEP)) + 1)
    edges_side = np.linspace(0.0, _CELL_SIDE, int(round(_CELL_SIDE / _CELL_STEP)) + 1)
    mesh = structured_box_mesh(edges_x, edges_side, edges_side)
    system = ElasticFEMSystem3D(mesh, 2, lambda: 'Bloch operator self-test')
    system.bloch = bloch_cell_3d(system.full, (True, False, False), (wavenumber, 0.0, 0.0))
    system.rigid_motions_allowed = rigid_allowed
    for face, components in holds:
        system.hold(system.full.face_dofs(system.face_faces(face)), **components)
    count = mesh.n_elements
    in_a = np.mod(mesh.centroids()[:, 0] - shift_cubes * _CELL_STEP, _CELL_PERIOD) < 0.5 * _CELL_PERIOD
    crystal = full_crystal(lithium_niobate_entry(_EULER))
    lame_lambda, mu = _lame(*_CELL_A[:2])
    isotropic = isotropic_matrix_3d(np.full(count, lame_lambda), np.full(count, mu))
    stiffness = np.where(in_a[:, None, None], isotropic, crystal.stiffness[None, :, :])
    density = np.where(in_a, _CELL_A[2], float(crystal.properties['rho']))
    system.assemble(stiffness, np.ones(count, dtype=bool))
    return system, system.mass(density)


def _cell_prolongation(system):
    from ...fem.dofs import bloch_prolongation
    return bloch_prolongation(*system.bloch.vector_masters(), system.free)[1]


def _cell_frequencies(system, mass, count=_CELL_MODES):
    """Sorted lowest `count` band frequencies [Hz] of an assembled cell (modal.solve_modes on its prolongation)."""
    from ...solvers.arpack_shift_invert import ArpackShiftInvertSolver
    from .modal import solve_modes
    solve = solve_modes(system.operator, mass, None, 0.0, count, 3, ArpackShiftInvertSolver(),
                        prolongation=_cell_prolongation(system))
    return np.sort([resonance.frequency for resonance in solve.resonances])


def _band_error(measured, expected):
    if len(measured) != len(expected):
        return math.inf
    return float(np.max(np.abs(np.asarray(measured) / np.asarray(expected) - 1.0)))


def _check_operator(_):
    """Hermitian reduced stiffness, the 2 pi / a shift, zone folding, a shifted cell and the periodic rigid check."""
    errors, tolerances, details = {}, {}, {}
    system, mass = _cell_system(1, 0, _CELL_HOLDS, _CELL_K)
    prolongation = _cell_prolongation(system)
    reduced = (prolongation.conj().T @ system.operator @ prolongation).tocsr()
    peak = float(np.max(np.abs(reduced.data)))
    errors['hermitian'] = float(np.max(np.abs((reduced - reduced.conj().T).data), initial=0.0)) / peak
    tolerances['hermitian'] = _HERMITIAN_TOLERANCE
    details['complex_pencil'] = bool(np.iscomplexobj(reduced.data))
    bands = _cell_frequencies(system, mass)
    shifted_k = _cell_frequencies(*_cell_system(1, 0, _CELL_HOLDS, _CELL_K + 2.0 * math.pi / _CELL_PERIOD))
    errors['k_plus_2pi_over_a'] = _band_error(shifted_k, bands)
    shifted_cell = _cell_frequencies(*_cell_system(1, 1, _CELL_HOLDS, _CELL_K))
    errors['shifted_cell'] = _band_error(shifted_cell, bands)
    gamma = _cell_frequencies(*_cell_system(1, 0, _CELL_HOLDS, 0.0))
    edge = _cell_frequencies(*_cell_system(1, 0, _CELL_HOLDS, math.pi / _CELL_PERIOD))
    folded = np.sort(np.concatenate([gamma, edge]))[:_CELL_MODES]
    supercell = _cell_frequencies(*_cell_system(2, 0, _CELL_HOLDS, 0.0))
    errors['zone_folding'] = _band_error(supercell, folded)
    for item in ('k_plus_2pi_over_a', 'shifted_cell', 'zone_folding'):
        tolerances[item] = _BAND_TOLERANCE
    details.update({'bands_Hz': bands.tolist(), 'gamma_Hz': gamma.tolist(), 'zone_edge_Hz': edge.tolist(),
                    'supercell_Hz': supercell.tolist()})
    rigid = {}
    try:   # rollers on y / z only, k = 0: the slide along x stays free
        _cell_system(1, 0, _ROLLER_HOLDS, 0.0)
        rigid['refused'] = False
    except ValueError as exc:
        rigid['refused'] = 'slide along x' in str(exc)
        rigid['message'] = str(exc)
    rigid['counted'] = _cell_system(1, 0, _ROLLER_HOLDS, 0.0, rigid_allowed=True)[0].n_rigid_motions
    try:
        rigid['bloch_k_motions'] = _cell_system(1, 0, _ROLLER_HOLDS, _CELL_K)[0].n_rigid_motions
    except ValueError as exc:
        rigid['bloch_k_motions'] = str(exc)
    passed = rigid['refused'] and rigid['counted'] == 1 and rigid['bloch_k_motions'] == 0
    errors['rigid_check'], tolerances['rigid_check'] = (0.0 if passed else math.inf), 1.0
    details['rigid'] = rigid
    return scaled_worst_result(errors, tolerances, **details)


# ---- solid_fem3d_bloch_loose_piece: a block with a void beside it in the period (CPU, no model) ----
# The cell and material A above; the solid fills cubes of the x period named by their index, the rest is void. A block
# of two cubes that touches x_lo opposite the void (0, 1), stands free inside (1, 2) or is cut in two by the periodic
# faces (0, 3) is one free body in the periodic medium: 6 rigid motions at any k and the same frequencies, to round-off
# (the Kuhn cubes are the same everywhere). The full bar continues into its image: 3 translations and the turn about x
# at k = 0, nothing at k != 0.
_BLOCKS = {'inside': (1, 2), 'opposite a void': (0, 1), 'cut by the faces': (0, 3)}


def _block_system(cubes, wavenumber):
    """(assembled ElasticFEMSystem3D, mass CSR) of the solid in the given cubes of the x period, no supports."""
    from ...fem.elasticity3d import isotropic_matrix_3d
    from ...fem.mesh3d import structured_box_mesh
    from .bloch3d import bloch_cell_3d
    from .system_fem3d import ElasticFEMSystem3D
    edges_x = np.linspace(0.0, _CELL_PERIOD, int(round(_CELL_PERIOD / _CELL_STEP)) + 1)
    mesh = structured_box_mesh(edges_x, edges_x[:2], edges_x[:2])
    system = ElasticFEMSystem3D(mesh, 2, lambda: 'Bloch loose piece self-test')
    system.bloch = bloch_cell_3d(system.full, (True, False, False), (wavenumber, 0.0, 0.0))
    system.rigid_motions_allowed = True
    solid = np.isin(np.floor(mesh.centroids()[:, 0] / _CELL_STEP), cubes)
    lame_lambda, mu = _lame(*_CELL_A[:2])
    count = mesh.n_elements
    system.assemble(isotropic_matrix_3d(np.full(count, lame_lambda), np.full(count, mu)) * solid[:, None, None], solid)
    return system, system.mass(np.where(solid, _CELL_A[2], 0.0))


def _check_loose_piece(_):
    from ...solvers.arpack_shift_invert import ArpackShiftInvertSolver
    from .modal import solve_modes
    target = 2.0 * math.pi * 0.25 * math.sqrt(_CELL_A[0] / _CELL_A[2]) / (4.0 * _CELL_STEP)   # half the bar's f_L
    counts, bands = {}, {}
    for name, cubes in _BLOCKS.items():
        system, mass = _block_system(cubes, _CELL_K)
        counts[name] = system.n_rigid_motions
        solve = solve_modes(system.operator, mass, None, target, _CELL_MODES, 3, ArpackShiftInvertSolver(),
                            prolongation=_cell_prolongation(system), rigid_motions=system.n_rigid_motions)
        bands[name] = sorted(resonance.frequency for resonance in solve.resonances)
    for name, wavenumber in (('bar, k = 0', 0.0), ('bar, k', _CELL_K)):
        counts[name] = _block_system((0, 1, 2, 3), wavenumber)[0].n_rigid_motions
    passed = counts == {**dict.fromkeys(_BLOCKS, 6), 'bar, k = 0': 4, 'bar, k': 0}
    errors = {name: _band_error(bands[name], bands['inside']) for name in _BLOCKS if name != 'inside'}
    tolerances = dict.fromkeys(errors, _BAND_TOLERANCE)
    errors['rigid_counts'], tolerances['rigid_counts'] = (0.0 if passed else math.inf), 1.0
    return scaled_worst_result(errors, tolerances, rigid=counts, bands_Hz=bands)


# ---- solid_fem3d_bloch_bulk_bands: all-periodic cells, a plane wave along x (isotropic, gamma, piezo) ----
# A 1 x 0.25 x 0.25 um cell of 125 nm Kuhn cubes (P2), every axis periodic, bloch_kx = 0.4 pi / a: the three lowest
# bands are the bulk plane waves exp(-j k x) (the folded ones lie above 1.6 pi / a), rho omega^2 = the eigenvalues of
# the Christoffel matrix Gamma_ik = c_i1k1 (Voigt columns xx, xy, xz) times k^2 (isotropic: c_T k twice, c_L k);
# piezo, the rotated LN of _EULER (no electrode: k != 0 excludes a constant phi):
# D_x = 0 stiffens it, Gamma + gamma gamma^T / (eps0
# eps_xx) with gamma_i = e_1J(i) (piezo_e11, _e16, _e15). Run gamma (isotropic, k = 0, target half the first folded
# band): the 4-fold transverse band c_T 2 pi / a, the three rigid translations dropped. P2 with k h <= 0.8.
_BULK_SIZE = (1.0 * UM, 0.25 * UM, 0.25 * UM)
_BULK_CELL = 0.125 * UM
_BULK_K = 0.4 * math.pi / _BULK_SIZE[0]
_BULK_ISOTROPIC = (100e9, 0.25, 2000.0)
_BULK_MODES = 3
_GAMMA_MODES = 4
_BULK_TOLERANCE = 1e-4      # relative frequency, k h = 0.16
_GAMMA_TOLERANCE = 1e-3     # relative frequency, k h = 0.79
_PERIODIC_ALL = {f'periodic_{axis}': True for axis in 'xyz'}
_BULK_RUNS = ('isotropic', 'gamma', 'piezo')   # piezo: the rotated crystal with piezoelectric on


def _isotropic_properties():
    youngs_modulus, poisson_ratio, density = _BULK_ISOTROPIC
    return _elastic(youngs_modulus, poisson_ratio, rho=density)


def _bulk_spec(run):
    from .selftests_fem3d import _solid_spec
    piezoelectric = run == 'piezo'
    material = (MaterialSpec('medium', properties=_isotropic_properties(), selection=['all'])
                if not piezoelectric
                else MaterialSpec('crystal', dispersion=[lithium_niobate_entry(_EULER)], selection=['all']))
    settings = {**_PERIODIC_ALL, 'bloch_kx': 0.0 if run == 'gamma' else _BULK_K, 'piezoelectric': piezoelectric}
    count = _BULK_MODES
    if run == 'gamma':
        settings['target_frequency'] = 0.5 * _gamma_reference()
        count = _GAMMA_MODES
    return _solid_spec(f'Self-test: Bloch bulk bands on tetrahedra ({run})', _BULK_SIZE, [material],
                       [FeatureSpec(_TABLE, 'resonance_table')], cell=_BULK_CELL,
                       study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': count}), settings=settings)


def _float32_constants(properties, names):
    return {name: float32_value(properties.get(name, 0.0)) for name in names}


def _isotropic_voigt():
    """(6 x 6 Voigt c [Pa], rho) of _BULK_ISOTROPIC as the float32 MaterialGrid stores it."""
    youngs_modulus, poisson_ratio, density = (float32_value(value) for value in _BULK_ISOTROPIC)
    lame_lambda, mu = _lame(youngs_modulus, poisson_ratio)
    stiffness = np.zeros((6, 6))
    stiffness[:3, :3] = lame_lambda
    stiffness[np.arange(3), np.arange(3)] += 2.0 * mu
    stiffness[np.arange(3, 6), np.arange(3, 6)] = mu
    return stiffness, density


def _crystal_voigt():
    """(6 x 6 Voigt c, 3 x 6 e, eps_xx (relative), rho) of the rotated LN as the float32 MaterialGrid stores them."""
    from ...fem.elasticity3d import STIFFNESS_NAMES
    from ...materials.crystal_tensors import full_crystal
    properties = full_crystal(lithium_niobate_entry(_EULER)).properties
    stiffness = np.zeros((6, 6))
    for name, value in _float32_constants(properties, STIFFNESS_NAMES).items():
        row, column = int(name[1]) - 1, int(name[2]) - 1
        stiffness[row, column] = stiffness[column, row] = value
    piezo = np.zeros((3, 6))
    for field in range(3):
        for voigt in range(6):
            piezo[field, voigt] = float32_value(properties.get(f'piezo_e{field + 1}{voigt + 1}', 0.0))
    return stiffness, piezo, float32_value(properties['eps_dc_xx']), float32_value(properties['rho'])


def _christoffel_frequencies(stiffness, density, wavenumber, piezo=None, permittivity_xx=None):
    """Sorted plane-wave frequencies [Hz] along x of a Voigt c (piezo: stiffened by gamma gamma^T / (eps0 eps_xx))."""
    christoffel = stiffness[np.ix_(_CHRISTOFFEL_X, _CHRISTOFFEL_X)].copy()
    if piezo is not None:
        coupling = piezo[0, _CHRISTOFFEL_X]
        christoffel += np.outer(coupling, coupling) / (EPS0 * permittivity_xx)
    velocities = np.sqrt(np.linalg.eigvalsh(christoffel) / density)
    return np.sort(velocities * wavenumber / (2.0 * math.pi))


def _gamma_reference():
    """[Hz] of the first folded transverse band at k = 0: c_T 2 pi / a."""
    stiffness, density = _isotropic_voigt()
    return math.sqrt(stiffness[3, 3] / density) / _BULK_SIZE[0]


def _bulk_expected(run):
    """Expected band frequencies [Hz] of a bulk run (piezo: stiffened by gamma gamma^T / (eps0 eps_xx))."""
    if run == 'gamma':
        return [_gamma_reference()] * _GAMMA_MODES
    if run == 'isotropic':
        return _christoffel_frequencies(*_isotropic_voigt(), _BULK_K).tolist()
    stiffness, piezo, permittivity_xx, density = _crystal_voigt()
    return _christoffel_frequencies(stiffness, density, _BULK_K, piezo, permittivity_xx).tolist()


def _table_frequencies(results):
    return sorted(float(row[1]) for row in results.result(_SOLID, _TABLE)['rows'])


def _check_bulk(results_by_name):
    """Table frequencies of each run against its Christoffel plane waves (gamma: the 4-fold folded band; piezo: the
    stiffened waves)."""
    errors, tolerances, details = {}, {}, {}
    for run, results in results_by_name.items():
        expected = _bulk_expected(run)
        measured = _table_frequencies(results)
        errors[run] = _band_error(measured, expected)
        tolerances[run] = _GAMMA_TOLERANCE if run == 'gamma' else _BULK_TOLERANCE
        details[run] = {'measured_Hz': measured, 'expected_Hz': expected}
    return scaled_worst_result(errors, tolerances, **details)


# ---- fem_gmsh3d_periodic: gmsh periodic surfaces of a holed, ribbed cell (skipped without gmsh) ----
# 0.5 x 0.5 x 0.2 um cell, periodic along x and y, with a z cylinder (r 0.15 um) in the middle and a box rib across the
# whole x period (its faces split both x sides alike): every hi-side node must have its lo-side partner at the
# translated position (periodic_node_partners) and the P2 Bloch masters must build (the Lagrange edge partners need no
# node order). error = the largest partner mismatch over the side length, tolerance 1e-9.
_GMSH_SIDE = 0.5 * UM
_GMSH_THICKNESS = 0.2 * UM
_GMSH_H_MAX = 0.08 * UM
_GMSH_TOLERANCE = 1e-9


def _check_gmsh_periodic(_):
    """Node partners along x and y of the gmsh cell, their position mismatch and the P2 Bloch masters."""
    from ...fem.dofs3d import bloch_masters, lagrange_dofs_3d
    from ...fem.gmsh3d import Solid, mesh_solids_with_gmsh
    from ...fem.gmsh_io import find_gmsh
    from ...fem.mesh3d import periodic_node_partners
    if find_gmsh() is None:
        return {'measured': 0.0, 'expected': 0.0, 'error': 0.0, 'tolerance': _GMSH_TOLERANCE,
                'details': {'skipped': 'gmsh not found (set OPEN_SOL_GMSH or put gmsh on PATH)'}}
    solids = [Solid('hole', 'cylinder', (0.5 * _GMSH_SIDE, 0.5 * _GMSH_SIDE, 0.0, 0.15 * UM, _GMSH_THICKNESS)),
              Solid('rib', 'box', (0.0, 0.03 * UM, 0.0, _GMSH_SIDE, 0.08 * UM, _GMSH_THICKNESS))]
    mesh = mesh_solids_with_gmsh((0.0, 0.0, 0.0, _GMSH_SIDE, _GMSH_SIDE, _GMSH_THICKNESS), solids, _GMSH_H_MAX,
                                 periodic_axes=('x', 'y'))
    errors, details = {}, {'n_points': mesh.n_points, 'n_elements': mesh.n_elements}
    for axis in (0, 1):
        name = 'xyz'[axis]
        try:
            partners = periodic_node_partners(mesh, axis)
        except ValueError as exc:
            errors[name], details[name] = math.inf, str(exc)
            continue
        hi_nodes = np.flatnonzero(partners >= 0)
        shift = np.zeros(3)
        shift[axis] = _GMSH_SIDE
        mismatch = mesh.points[hi_nodes] - shift - mesh.points[partners[hi_nodes]]
        errors[name] = float(np.max(np.abs(mismatch))) / _GMSH_SIDE
        details[name] = {'pairs': int(hi_nodes.size)}
    try:
        master, _ = bloch_masters(lagrange_dofs_3d(mesh, 2), {0: math.pi / _GMSH_SIDE, 1: 0.0})
        details['p2_masters_moved'] = int(np.count_nonzero(master != np.arange(master.size)))
        errors['p2_masters'] = 0.0
    except ValueError as exc:
        errors['p2_masters'], details['p2_masters'] = math.inf, str(exc)
    return worst_result(errors, _GMSH_TOLERANCE, **details)


# ---- template 'solid_bloch_band_diagram_3d': a corrugated silicon nanobeam cell, bands over k_x ----
BAND_DIAGRAM_3D_LABEL = 'Phononic nanobeam band diagram (3D)'
BAND_DIAGRAM_3D_DESCRIPTION = (
    'Solid mechanics 3D on builtin tetrahedra: one unit cell (a = 0.5 um) of a free-standing silicon nanobeam (0.25 x '
    '0.25 um core) with a 0.75 um wide wing over the middle half of the period, periodic along x with bloch_kx = '
    'k_fraction 2 pi / a swept over 0-0.5 (Gamma-X); an eigenfrequency study per k lists the 8 bands nearest 4 GHz '
    '(resonance_table; target > 0 drops the rigid modes at Gamma). The bands per k form the band diagram; gaps between '
    'them are the phononic band gaps of the corrugation. mode_shapes keeps every mode on the beam surface per k '
    '(View in browser on the canvas showing a solid field, or show <run dir> --html: animated modes beside the '
    'band diagram).')
_TEMPLATE_PERIOD = 0.5e-6
_TEMPLATE_WIDTH = 0.75e-6        # wing width (domain y)
_TEMPLATE_CORE = 0.25e-6         # core width and the film thickness
_TEMPLATE_K_FRACTIONS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
_TEMPLATE_TARGET = 4e9           # Hz
_TEMPLATE_BANDS = 8
_SHAPES = 'shapes'               # the template's mode_shapes feature
_TEMPLATE_YOUNGS, _TEMPLATE_POISSON, _TEMPLATE_DENSITY = 169e9, 0.28, 2329.0   # silicon, isotropic (Pa, 1, kg/m^3)


def solid_bloch_band_diagram_3d_spec():
    """Template 'solid_bloch_band_diagram_3d': corrugated nanobeam cell, k sweep along x, eigenfrequency study."""
    core_low = 0.5 * (_TEMPLATE_WIDTH - _TEMPLATE_CORE)
    geometry = [GeometrySpec('core', 'box', {'x0': 0.0, 'y0': core_low, 'z0': 0.0, 'x1': _TEMPLATE_PERIOD,
                                             'y1': core_low + _TEMPLATE_CORE, 'z1': _TEMPLATE_CORE}),
                GeometrySpec('wing', 'box', {'x0': 0.25 * _TEMPLATE_PERIOD, 'y0': 0.0, 'z0': 0.0,
                                             'x1': 0.75 * _TEMPLATE_PERIOD, 'y1': _TEMPLATE_WIDTH,
                                             'z1': _TEMPLATE_CORE})]
    settings = {'discretization': 'quadratic', 'periodic_x': True, 'bloch_kx': 'k_fraction * 2 * pi / a',
                'target_frequency': _TEMPLATE_TARGET}
    return ModelSpec(
        title=BAND_DIAGRAM_3D_LABEL,
        parameters=[ParameterSpec('a', _TEMPLATE_PERIOD, 'lattice constant [m]'),
                    ParameterSpec('k_fraction', _TEMPLATE_K_FRACTIONS[-1],
                                  'Bloch kx in units of 2 pi / a (Gamma-X: 0-0.5)')],
        domain=DomainSpec(size_x=_TEMPLATE_PERIOD, size_y=_TEMPLATE_WIDTH, size_z=_TEMPLATE_CORE),
        geometry=geometry,
        materials=[MaterialSpec('silicon', properties={
            **_elastic(_TEMPLATE_YOUNGS, _TEMPLATE_POISSON, rho=_TEMPLATE_DENSITY), 'mechanical_loss_factor': 0.0},
                                selection=['core', 'wing'])],
        physics=[PhysicsSpec(_SOLID, 'solid_mechanics_3d', settings=settings,
                             features=[FeatureSpec(_TABLE, 'resonance_table'),
                                       FeatureSpec(_SHAPES, 'mode_shapes')])],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=62.5e-9, mesher='builtin')],
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': _TEMPLATE_BANDS},
                        sweep=SweepSpec('k_fraction', list(_TEMPLATE_K_FRACTIONS), reuse_build=True)))


# ---- solid_fem3d_bloch_mode_shapes: the mode_shapes result of the template cell at one k ----
# The template without its sweep at k_fraction 0.25 (k a = pi / 2, a complex Bloch pencil), cpu, plus a mode_shapes
# feature: its frequencies / numbers are the resonance_table rows; on every x_lo / x_hi surface node pair u_hi = u_lo
# exp(-j k a) (phase_convention); the triangles close the solid outward (divergence theorem: sum a . (b x c) / 6 = the
# drawn core + wing volume, exact on the conforming Kuhn mesh); keys, dtypes and shapes as RESULT_KIND_DOCS.
_SHAPES_K_FRACTION = 0.25
_SHAPES_CELL = 0.125 * UM         # on every core / wing face; each check is exact on any conforming mesh
_SHAPES_BLOCH_TOLERANCE = 1e-6    # of the peak |u| (1 m): float32 storage of the displacement
_SHAPES_EXACT_TOLERANCE = 1e-12   # relative: copies of the same float64 numbers / exact geometry
_SHAPES_DTYPES = {'nodes': ('float64', 2), 'triangles': ('int32', 2), 'resonance_number': ('int32', 1),
                  'frequency': ('float64', 1), 'q_factor': ('float64', 1), 'displacement_re': ('float32', 3),
                  'displacement_im': ('float32', 3), 'bloch_k': ('float64', 1), 'periodic': ('int8', 1),
                  'period': ('float64', 1), 'window': ('float64', 1), 'density': ('float64', 1),
                  'stress_re': ('float32', 3),
                  'stress_im': ('float32', 3), 'strain_re': ('float32', 3), 'strain_im': ('float32', 3)}
_SHAPES_HOOKE_TOLERANCE = 1e-5    # of the peak |stress|: sigma = lambda tr(eps) I + 2 mu eps on float32 stress / strain


def _mode_shapes_spec():
    """The band-diagram template (which holds the mode_shapes feature _SHAPES) at k_fraction _SHAPES_K_FRACTION, no
    sweep, cpu backend, cells of _SHAPES_CELL."""
    spec = solid_bloch_band_diagram_3d_spec()
    parameters = [replace(parameter, expression=_SHAPES_K_FRACTION) if parameter.name == 'k_fraction' else parameter
                  for parameter in spec.parameters]
    physics = [replace(entry, features=[replace(feature, params={**feature.params, 'fields': 'stress_strain'})
                                        if feature.name == _SHAPES else feature for feature in entry.features])
               for entry in spec.physics]
    return replace(spec, title='Self-test: mode shapes of the phononic nanobeam cell', parameters=parameters,
                   physics=physics, meshes=[replace(spec.meshes[0], dx=_SHAPES_CELL)],
                   study=replace(spec.study, sweep=None),
                   solver_defaults=SolverDefaultsSpec(backend='cpu'))


def _contract_problems(shapes):
    """[text] of mode_shapes keys missing or of another dtype / rank / size than RESULT_KIND_DOCS."""
    problems = [f'{key} missing' for key in (*_SHAPES_DTYPES, 'kind', 'phase_convention', 'unit') if key not in shapes]
    for key, (dtype, rank) in _SHAPES_DTYPES.items():
        value = shapes.get(key)
        if value is not None and (str(np.asarray(value).dtype) != dtype or np.ndim(value) != rank):
            problems.append(f'{key}: {np.asarray(value).dtype} rank {np.ndim(value)}, expected {dtype} rank {rank}')
    if problems:
        return problems
    n_nodes, count = shapes['nodes'].shape[0], shapes['frequency'].size
    expected_shapes = {'nodes': (n_nodes, 3), 'triangles': (shapes['triangles'].shape[0], 3),
                       'resonance_number': (count,), 'q_factor': (count,), 'displacement_re': (count, n_nodes, 3),
                       'displacement_im': (count, n_nodes, 3), 'bloch_k': (3,), 'periodic': (3,), 'period': (3,),
                       'window': (6,), 'density': (n_nodes,), **{f'{tensor}_{part}': (count, n_nodes, 6) for tensor in
                                                 ('stress', 'strain') for part in ('re', 'im')}}
    problems += [f'{key}: shape {shapes[key].shape}, expected {shape}' for key, shape in expected_shapes.items()
                 if shapes[key].shape != shape]
    if shapes['triangles'].min() < 0 or shapes['triangles'].max() >= n_nodes:
        problems.append('triangles index outside nodes')
    if shapes['kind'] != 'mode_shapes' or shapes['unit'] != 'm' or 'exp(-j k L)' not in shapes['phase_convention']:
        problems.append(f"kind / unit / phase_convention: {shapes['kind']!r}, {shapes['unit']!r}, "
                        f"{shapes['phase_convention']!r}")
    return problems


def _check_mode_shapes(results_by_name):
    """Frequencies against the resonance table, the Bloch relation on the periodic surface pairs, the outward closed
    surface volume, the cell data and the result contract."""
    from scipy.spatial import cKDTree
    results = results_by_name['cell']
    shapes = results.result(_SOLID, _SHAPES)
    rows = results.result(_SOLID, _TABLE)['rows']
    errors, tolerances, details = {}, {}, {}
    problems = _contract_problems(shapes)
    errors['contract'], tolerances['contract'] = (math.inf if problems else 0.0), 1.0
    details['contract_problems'] = problems
    if problems:
        return scaled_worst_result(errors, tolerances, **details)
    table = np.array([float(row[1]) for row in rows])
    numbers_match = np.array_equal(shapes['resonance_number'], [int(row[0]) for row in rows])
    errors['frequencies'] = (_band_error(shapes['frequency'], table) if numbers_match else math.inf)
    nodes, triangles = shapes['nodes'], shapes['triangles']
    displacement = shapes['displacement_re'].astype(np.float64) + 1j * shapes['displacement_im']
    low = np.flatnonzero(np.isclose(nodes[:, 0], nodes[:, 0].min(), rtol=0.0, atol=1e-6 * _TEMPLATE_PERIOD))
    high = np.flatnonzero(np.isclose(nodes[:, 0], nodes[:, 0].max(), rtol=0.0, atol=1e-6 * _TEMPLATE_PERIOD))
    distance, partner = cKDTree(nodes[low][:, 1:]).query(nodes[high][:, 1:])
    wavenumber = _SHAPES_K_FRACTION * 2.0 * math.pi / _TEMPLATE_PERIOD
    paired = len(low) == len(high) > 0 and float(distance.max()) <= 1e-9 * _TEMPLATE_PERIOD
    mismatch = displacement[:, high] - displacement[:, low[partner]] * np.exp(-1j * wavenumber * _TEMPLATE_PERIOD)
    peak = float(np.abs(displacement).max())
    errors['bloch_relation'] = float(np.abs(mismatch).max()) / peak if paired and peak > 0.0 else math.inf
    corner = nodes[triangles]
    volume = float(np.einsum('ij,ij->i', corner[:, 0], np.cross(corner[:, 1], corner[:, 2])).sum()) / 6.0
    expected_volume = _TEMPLATE_CORE * (_TEMPLATE_PERIOD * _TEMPLATE_CORE
                                        + 0.5 * _TEMPLATE_PERIOD * (_TEMPLATE_WIDTH - _TEMPLATE_CORE))
    errors['outward_surface_volume'] = abs(volume / expected_volume - 1.0)
    cell_size = [_TEMPLATE_PERIOD, _TEMPLATE_WIDTH, _TEMPLATE_CORE]
    cell = np.concatenate([shapes['bloch_k'] / np.array([wavenumber, 1.0, 1.0]) - [1.0, 0.0, 0.0],
                           shapes['period'] / cell_size - 1.0,
                           (shapes['window'][3:] - shapes['window'][:3]) / cell_size - 1.0])   # no PML: the window
    errors['cell'] = (float(np.abs(cell).max()) if np.array_equal(shapes['periodic'], [1, 0, 0]) else math.inf)
    # one isotropic material: the nodal averages of stress and strain keep Hooke's law exactly (columns xx, yy, zz,
    # xy, xz, yz, tensor shear strain), complex parts each
    lame_lambda, mu = _lame(_TEMPLATE_YOUNGS, _TEMPLATE_POISSON)
    stress = shapes['stress_re'].astype(np.float64) + 1j * shapes['stress_im']
    strain = shapes['strain_re'].astype(np.float64) + 1j * shapes['strain_im']
    hooke = 2.0 * mu * strain
    hooke[..., :3] += lame_lambda * strain[..., :3].sum(axis=-1, keepdims=True)
    stress_peak = float(np.abs(stress).max())
    errors['hooke'] = float(np.abs(stress - hooke).max()) / stress_peak if stress_peak > 0.0 else math.inf
    errors['density'] = float(np.abs(shapes['density'] / _TEMPLATE_DENSITY - 1.0).max())
    tolerances.update({'frequencies': _SHAPES_EXACT_TOLERANCE, 'bloch_relation': _SHAPES_BLOCH_TOLERANCE,
                       'outward_surface_volume': _SHAPES_EXACT_TOLERANCE, 'cell': _SHAPES_EXACT_TOLERANCE,
                       'hooke': _SHAPES_HOOKE_TOLERANCE, 'density': _SHAPES_EXACT_TOLERANCE})
    details.update({'n_nodes': int(nodes.shape[0]), 'n_triangles': int(triangles.shape[0]),
                    'periodic_pairs': int(len(high)), 'complex_modes': bool(np.abs(shapes['displacement_im']).max()),
                    'frequencies_Hz': shapes['frequency'].tolist(), 'volume_m3': volume,
                    'expected_volume_m3': expected_volume})
    return scaled_worst_result(errors, tolerances, **details)


# ---- solid_fem3d_bloch_relaxed_prestress (CPU, no model): the relaxed prestress of a free Bloch cell ----
# A 0.4 x 0.4 x 0.2 um cell (P2, 0.1 um Kuhn cubes), periodic along x and y with bloch_kx = 0.3 pi / a (the vibration
# phase; the static state relaxes on the phase-1 cell), no support at all (3 free translations: gauge pins), isotropic
# (E 100 GPa, nu 0.3), initial_stress_xx = Sx and _zz = Sz, stress_stiffening. The periodic constraint keeps the in-plane
# mean strain 0 and the free z faces relax sigma_zz: eps_zz = -Sz / (lambda + 2 mu), so u_x, u_y are uniform (a
# translation), u_z = eps_zz z + c (exact in P2), and the total stress (Sx + lambda eps_zz, lambda eps_zz, 0) is uniform:
# K_sigma equals that of the uniform analytic stress to round-off. A body force f_z on the free cell has a net resultant,
# 1e-4 of the nodal forces of the initial stress, and must raise the unbalanced-load ValueError.
_RELAX_CELL = (0.4 * UM, 0.4 * UM, 0.2 * UM)
_RELAX_STEP = 0.1 * UM
_RELAX_ELASTIC = (100e9, 0.3)
_RELAX_STRESS = (1e9, 0.5e9)         # Sx, Sz [Pa]
_RELAX_K = 0.3 * math.pi / _RELAX_CELL[0]
_RELAX_TOLERANCE = 1e-8              # direct solve of an exact discrete field


def _relaxed_cell_physics(body_force_z=0.0):
    """SolidMechanicsFEMPhysics3D (P2, cpu, stress_stiffening) of the free periodic cell."""
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import structured_box_mesh
    from .solver_fem3d import SolidMechanicsFEMPhysics3D
    edges = [np.linspace(0.0, side, int(round(side / _RELAX_STEP)) + 1) for side in _RELAX_CELL]
    domain = TetrahedronDomain(structured_box_mesh(*edges), backend='cpu')
    physics = SolidMechanicsFEMPhysics3D(domain, order=2, periodic=(True, True, False), bloch_k=(_RELAX_K, 0.0, 0.0),
                                         stress_stiffening=True)
    material = {'youngs_modulus': _RELAX_ELASTIC[0], 'poisson_ratio': _RELAX_ELASTIC[1],
                'initial_stress_xx': _RELAX_STRESS[0], 'initial_stress_zz': _RELAX_STRESS[1]}
    domain.materials.add_properties({name: 0.0 for name in material if name not in domain.materials.property_names()})
    for name, value in material.items():
        domain.materials.assign(name, None, value)
    if body_force_z:
        physics.add_body_force(np.ones(domain.n_elements, dtype=bool), 0.0, 0.0, body_force_z)
    return physics


def _check_relaxed_cell(_):
    from ...fem.elasticity import StressField
    from ...fem.elasticity3d import assemble_geometric_stiffness_3d
    from ...model.selftest_helpers import raises
    from .materials import PRESTRESS_ARRAYS_3D
    physics = _relaxed_cell_physics()
    text = physics.solve_static_state(with_loads=True)
    system = physics.system
    lame_lambda, mu = _lame(*(float32_value(value) for value in _RELAX_ELASTIC))
    stress_x, stress_z = (float32_value(value) for value in _RELAX_STRESS)
    strain_zz = -stress_z / (lame_lambda + 2.0 * mu)
    active = np.asarray(system.active, dtype=bool)
    points = system.full.dof_points()[active]
    displacement = np.asarray(system.unknown, dtype=np.float64)[active]
    scale = abs(strain_zz) * _RELAX_CELL[2]
    errors, tolerances = {}, {}
    for index, axis in enumerate('xy'):
        values = displacement[:, index]
        errors[f'u_{axis} uniform'] = float(np.ptp(values)) / scale
    shifted = displacement[:, 2] - strain_zz * points[:, 2]
    errors['u_z = eps_zz z + c'] = float(np.ptp(shifted)) / scale
    relaxed = np.zeros((physics.domain.n_elements, len(PRESTRESS_ARRAYS_3D)))
    relaxed[:, PRESTRESS_ARRAYS_3D.index('initial_stress_xx')] = stress_x + lame_lambda * strain_zz
    relaxed[:, PRESTRESS_ARRAYS_3D.index('initial_stress_yy')] = lame_lambda * strain_zz
    expected = assemble_geometric_stiffness_3d(system.full, StressField(prescribed=relaxed),
                                               elements=np.ones(physics.domain.n_elements, dtype=bool)).tocsr()
    measured = physics._prestress[1]
    errors['K_sigma'] = float(abs(measured - expected).max()) / float(abs(expected).max())
    for name in errors:
        tolerances[name] = _RELAX_TOLERANCE
    checks = {'relaxed on the phase-1 cell': 'phase 1' in text,
              'unbalanced body force raises': raises(
                  lambda: _relaxed_cell_physics(body_force_z=1e12).solve_static_state(with_loads=True))}
    for name, passed in checks.items():
        errors[name], tolerances[name] = (0.0 if passed else math.inf), 1.0
    return scaled_worst_result(errors, tolerances, text=text, strain_zz=strain_zz)


BLOCH_FEM_3D_CASES = (
    SelfTestCase(
        name='solid_fem3d_bloch_operator', label='Solid mechanics 3D on tetrahedra: Bloch cell operator identities',
        description=('bloch3d and modal.solve_modes directly (no model run, P2): a 0.5 x 0.25 x 0.25 um slab cell of '
                     '0.125 um Kuhn cubes, isotropic material (E 100 GPa, nu 0.3) on the first half of the x period and '
                     f'lithium niobate at euler_deg {_EULER} on the second, periodic along x, Fixed y_lo, rollers z_lo / '
                     f'z_hi: P^H K P Hermitian (relative {_HERMITIAN_TOLERANCE:g}); the {_CELL_MODES} lowest bands at k '
                     'and k + 2 pi / a, the cell shifted by a / 4 and the two-period supercell at k = 0 against the '
                     'cell at k = 0 and pi / a (zone folding) within '
                     f'{_BAND_TOLERANCE:g}; the periodic rigid-mode check (rollers on y / z only: the slide along x '
                     'refused at k = 0, counted as 1 motion when allowed, none at k != 0). measured = error = the worst '
                     'deviation in tolerance units, tolerance 1.'),
        specs=dict, check=_check_operator),
    SelfTestCase(
        name='solid_fem3d_bloch_loose_piece', label='Solid mechanics 3D on tetrahedra: a Bloch cell with voids',
        description=('ElasticFEMSystem3D directly (no model run, P2, 4 x 1 x 1 cubes), periodic along x at k = 0.3 pi '
                     '/ a: a block of two cubes standing free in the cell, touching x_lo opposite a void, or cut in '
                     f'two by the periodic faces has the same {_CELL_MODES} frequencies (relative {_BAND_TOLERANCE:g}) '
                     'and 6 rigid motions; the bar through the cell has 4 at k = 0 and none at k. measured = error = '
                     'the worst deviation in tolerance units, tolerance 1.'),
        specs=dict, check=_check_loose_piece, max_wall_time=60.0),
    SelfTestCase(
        name='solid_fem3d_bloch_relaxed_prestress',
        label='Solid mechanics 3D on tetrahedra: relaxed prestress of a free Bloch cell (phase-1 static state)',
        description=('SolidMechanicsFEMPhysics3D directly (no model run, CPU, P2): a free 0.4 x 0.4 x 0.2 um cell of '
                     '0.1 um Kuhn cubes, periodic along x and y with bloch_kx = 0.3 pi / a, no support (its 3 '
                     'translations pinned by the gauge), E 100 GPa, nu 0.3, initial_stress_xx 1 GPa and _zz 0.5 GPa, '
                     'stress_stiffening: solve_static_state relaxes on the phase-1 cell, the free z faces release '
                     'sigma_zz (eps_zz = -Sz / (lambda + 2 mu), u_x / u_y uniform, u_z = eps_zz z + c) and K_sigma '
                     'equals that of the uniform stress (Sx + lambda eps_zz, lambda eps_zz, 0), within '
                     f'{_RELAX_TOLERANCE:g}; a body force along z on the free cell raises the unbalanced-load error. '
                     'measured = error in tolerance units, tolerance 1.'),
        specs=dict, check=_check_relaxed_cell),
    SelfTestCase(
        name='solid_fem3d_bloch_bulk_bands', label='Solid mechanics 3D on tetrahedra: Bloch bulk bands (Christoffel)',
        description=('eigenfrequency study of solid_mechanics_3d on quadratic builtin tetrahedra (125 nm Kuhn cubes) of '
                     'a 1 x 0.25 x 0.25 um cell, periodic along x, y and z with bloch_kx = 0.4 pi / a: the 3 lowest '
                     'bands are the plane waves along x, rho omega^2 = eig(Gamma) k^2 with the Christoffel matrix '
                     'Gamma_ik = c_i1k1. Runs isotropic (E 100 GPa, nu 0.25, rho 2000: c_T twice and c_L) '
                     f'within {_BULK_TOLERANCE:g}, gamma '
                     '(isotropic, k = 0, target half the first folded band: its 4 modes at c_T 2 pi / a, the 3 rigid '
                     f'translations dropped) within {_GAMMA_TOLERANCE:g}, and piezo (lithium niobate at euler_deg '
                     f'{_EULER}: three quasi-waves, piezoelectric on, '
                     'no electrode: k != 0 excludes a constant potential; D_x = 0 stiffens the Christoffel matrix by '
                     'gamma gamma^T / (eps0 eps_xx), gamma = (e11, e16, e15) of the rotated crystal) within '
                     f'{_BULK_TOLERANCE:g}. Pins the periodic identification over three axes (edges and corners), the '
                     'complex Hermitian eigen path, the rigid-mode drop and the coupled Bloch pencil (phi with the u '
                     'phase, massless phi rows; the former solid_fem3d_bloch_piezo). measured = error = the worst '
                     'deviation in tolerance units, tolerance 1.'),
        specs=lambda: {run: _bulk_spec(run) for run in _BULK_RUNS}, check=_check_bulk),
    SelfTestCase(
        name='fem_gmsh3d_periodic', label='fem gmsh3d: periodic surfaces of a holed cell',
        description=('fem.gmsh3d.mesh_solids_with_gmsh with periodic_axes x and y (needs gmsh, else skipped and noted) '
                     'on a 0.5 x 0.5 x 0.2 um cell with a z cylinder in the middle and a box rib across the x period: '
                     'every hi-side node on x_hi / y_hi has its lo-side partner (fem.mesh3d.periodic_node_partners) at '
                     f'the translated position within {_GMSH_TOLERANCE:g} of the side, and the P2 Bloch masters build '
                     '(Lagrange edge partners without the node-order rule). Pins the .geo Periodic Surface rows.'),
        specs=dict, check=_check_gmsh_periodic),
    SelfTestCase(
        name='solid_fem3d_bloch_mode_shapes', label='Solid mechanics 3D on tetrahedra: Bloch mode shapes result',
        description=('The solid_bloch_band_diagram_3d template without its sweep at k_fraction '
                     f'{_SHAPES_K_FRACTION:g} (bloch_kx a = pi / 2: complex modes), 125 nm cells, cpu backend, plus a '
                     'mode_shapes feature: resonance_number and frequency equal the resonance_table rows (relative '
                     f'{_SHAPES_EXACT_TOLERANCE:g}); on every x_lo / x_hi surface node pair u_hi = u_lo exp(-j k a) '
                     f'(the phase_convention) within {_SHAPES_BLOCH_TOLERANCE:g} of the peak |u| (float32 storage); '
                     'the P2-split surface triangles close the solid outward: sum a . (b x c) / 6 = the core + wing '
                     f'volume within {_SHAPES_EXACT_TOLERANCE:g} (conforming builtin mesh); bloch_k, periodic, '
                     'period of the cell; fields stress_strain: the stored stress and strain keep Hooke\'s law of the '
                     f'one isotropic material within {_SHAPES_HOOKE_TOLERANCE:g} of the peak stress (float32), density '
                     f'= {_TEMPLATE_DENSITY:g} kg/m^3 at every node; the key / dtype / shape contract of '
                     'RESULT_KIND_DOCS. measured = error = the worst deviation in tolerance units, tolerance 1.'),
        specs=lambda: {'cell': _mode_shapes_spec()}, check=_check_mode_shapes),
)
