"""Self-tests of the full permittivity tensors of the tetrahedral Nedelec solve (fem_tensor3d, CPU): element blocks
against direct quadrature, plane waves through turned-crystal and gyrotropic media against the closed form (rotation
sense, non-reciprocity), losses, the error indicator under a rotation, crystal entries with a refractive index and the
refusals."""
import copy
import math

import numpy as np

from ...core.constants import C0, MU0, TETRAHEDRON_MESH
from ...model.schema import FREQUENCY_DOMAIN_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, lithium_niobate_entry, max_relative_error
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

_WAVELENGTH = 1e-6
_OMEGA = 2.0 * math.pi * C0 / _WAVELENGTH
_SEED = 5

# ---- element blocks ----
_BLOCK_RTOL = 1e-11               # two evaluations of the same quadrature sums (relative to the largest entry)
_BEND = 0.03                      # mid-edge displacement of the bent edges / edge length
_PLACES = ((0, 1), (0, 2), (1, 2))   # xy, xz, yz

# ---- plane waves (a column uniform across, PML at both ends) ----
_STEP = 0.08e-6                   # element cell size [m]: k h ~ 0.8 in the medium (quadratic elements)
_WINDOW_CELLS = 12                # window length in cells (z), _SHELL_CELLS PML cells beyond each end
_SHELL_CELLS = 5
_SHEETS = (2, 9)                  # window cells holding the current sheets a and b (7 cells apart, 0.56 um)
_EPS = 2.25
_DENSITY = 1e13                   # sheet current density [A/m^2]: S entries of order 1 (S = T - identity)
_WAVE_TOLERANCE = 0.03            # |T - closed form| / max |T|: mesh dispersion over ~5 rad and the discrete PML
_PAIR_RTOL = 1e-9                 # reciprocity relations of one discrete operator (direct solves)
_NONRECIPROCAL_SHARE = 0.1        # |S - S^T| / max |S| at least, with a gyration along the wave
# (shear (xy, xz, yz), gyration (x, y, z)): g along the wave, a crystal turned about z, one tilted out of the plane
# with a transverse gyration
_MEDIA = {'gyration': ((0.0, 0.0, 0.0), (0.0, 0.0, 0.3)), 'turned': ((0.3, 0.0, 0.0), (0.0, 0.0, 0.0)),
          'tilted': ((0.0, 0.6, 0.3), (0.35, 0.0, 0.0))}

# ---- losses, indicator ----
_BALANCE_RTOL = 1e-8              # source power vs element losses in a closed box (direct solve)
_INDICATOR_RTOL = 1e-9            # eta^2 of one field in two frames
_TURN = (20.0, 35.0, 50.0)        # Euler angles [deg]

# ---- model runs ----
_BOX = 0.6e-6                     # closed PEC box [m], 3 cells per side
_INDICES = (2.2, 1.8)             # n_o, n_e: illustrative, not a material's
_ENTRY_RTOL = 1e-6                # float32 material arrays of equal values
_COUPLING_SHARE = 1e-3            # energy change by the off-diagonal entries at least


def _tensor(shear, gyration):
    """(3, 3) off-diagonal tensor of the documented convention: symmetric xy, xz, yz and eps_xy = +j g_z, eps_yz =
    +j g_x, eps_zx = +j g_y with the opposite sign transposed."""
    tensor = np.zeros((3, 3), dtype=np.complex128)
    for (i, j), value in zip(_PLACES, shear):
        tensor[i, j] = tensor[j, i] = value
    g_x, g_y, g_z = gyration
    return tensor + 1j * np.array([[0.0, g_z, -g_y], [-g_z, 0.0, g_x], [g_y, -g_x, 0.0]])


def _uniform_physics(mesh, faces, eps, shear, gyration, npml=1):
    """FEMPhysics3D (degree 2, private host SuperLU) of one uniform medium: eps (3,) diagonal, off-diagonal parts."""
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D
    from .fem_tensor3d import tensor_materials
    n = mesh.n_elements
    pec = np.zeros(n, dtype=bool)
    tensors = tensor_materials(np.tile(np.asarray(shear), (n, 1)), np.tile(np.asarray(gyration), (n, 1)), pec)
    diagonal = np.tile(np.asarray(eps, dtype=np.complex128), (n, 1))
    return FEMPhysics3D(mesh, BoundaryConfig3D(faces, npml=npml, kappa_max=1.0),
                        materials=lambda omega: (diagonal, np.ones(n, dtype=np.complex128), pec), element_order=2,
                        wavelength=_WAVELENGTH, tensor_materials=lambda omega: tensors)


# ---- em3d_fem_tensor_blocks ----
def _reference_blocks(dofs, elements, tensor, degree):
    """(m, n, n) sum_q w |det J| W_i . T W_j over `elements` with the physical basis J^-T w formed at every point of the
    P2 map; tensor: points (m, q, 3) -> (m, q, 3, 3)."""
    from ...fem.curved3d import p2_geometry
    from ...fem.elements3d import nedelec_basis_3d
    from ...fem.quadrature3d import tetrahedron_rule
    rule = tetrahedron_rule(degree)
    points, _, determinant, inverse = p2_geometry(dofs.mesh, elements, rule.points)
    reference, _ = nedelec_basis_3d(dofs.order, rule.points)
    basis = np.einsum('mqji,qnj->mqni', inverse, reference)
    mapped = np.einsum('mqab,mqnb->mqna', tensor(points), basis) * (np.abs(determinant) * rule.weights)[..., None, None]
    return np.einsum('mqia,mqja->mij', basis, mapped)


def _check_blocks(_):
    from dataclasses import replace

    from ...fem.assembly3d import CURVED_EXTRA_DEGREE, nedelec_off_diagonal_blocks_3d
    from ...fem.dofs3d import nedelec_dofs_3d
    from ...fem.elements3d import tetrahedron_geometry
    from ...fem.mesh3d import structured_box_mesh
    checks, rng = SubChecks(), np.random.default_rng(_SEED)
    base = structured_box_mesh([0.0, 0.7, 1.5], [0.0, 1.1, 1.9], [0.0, 0.8])
    ends = base.points[base.edges]
    midpoints = ends.mean(axis=1)
    bent = np.flatnonzero(rng.random(base.n_edges) < 0.1)
    midpoints[bent] += _BEND * (np.linalg.norm(ends[bent, 1] - ends[bent, 0], axis=1)[:, None]
                                * rng.standard_normal((bent.size, 3)))
    mesh = replace(base, edge_midpoints=midpoints)
    elements = rng.permutation(mesh.n_elements)   # any order: the blocks follow it
    curved = mesh.curved_elements()[elements]
    signs = np.sign(tetrahedron_geometry(mesh, elements).determinant)
    checks.add('straight_and_curved_of_both_orientations', curved.any() and not curved.all() and np.ptp(signs) == 2.0,
               [int(curved.sum()), float(signs.sum())])
    shear, gyration = (rng.standard_normal((mesh.n_elements, 3)) for _ in range(2))
    tensors = np.stack([_tensor(*rows) for rows in zip(shear, gyration)])

    def stretches(points):
        return 1.2 + points * np.array([0.1 - 0.4j, -0.3j, 0.05 - 0.6j])

    for order in (1, 2):
        dofs = nedelec_dofs_3d(mesh, order)
        degree = 2 * order
        for label, stretch in (('plain', None), ('stretched', stretches)):
            blocks = nedelec_off_diagonal_blocks_3d(dofs, elements, shear, gyration, stretches=stretch, degree=degree)
            reference = np.empty_like(blocks)
            for part, part_degree in ((~curved, degree), (curved, degree + CURVED_EXTRA_DEGREE)):
                def physical(points, rows=tensors[part]):   # det S S^-1 T S^-1
                    if stretch is None:
                        return np.broadcast_to(rows[:, None], points.shape[:2] + (3, 3))
                    s = stretch(points)
                    return np.prod(s, axis=-1)[..., None, None] * rows[:, None] / (s[..., None] * s[..., None, :])
                reference[part] = _reference_blocks(dofs, elements[part], physical, part_degree)
            checks.add_error(f'{label}_p{order}', max_relative_error(blocks, reference), _BLOCK_RTOL)
        only = nedelec_off_diagonal_blocks_3d(dofs, elements, shear=shear)
        checks.add(f'real_shear_blocks_real_p{order}', np.isrealobj(only))
        checks.add_error(f'real_shear_blocks_symmetric_p{order}', max_relative_error(only, only.swapaxes(1, 2)),
                         _BLOCK_RTOL)
        only = nedelec_off_diagonal_blocks_3d(dofs, elements, axial=gyration)
        checks.add_error(f'real_gyration_blocks_hermitian_p{order}',
                         max_relative_error(only, np.conj(only.swapaxes(1, 2))), _BLOCK_RTOL)
    return checks.result()


# ---- em3d_fem_tensor_waves ----
def _sheet_term(currents):
    """A DrivenBoundaryTerm3D whose excitations are VolumeCurrent3D sheets: S_ij = g_i^T A^-1 j omega mu0 g_j -
    delta_ij, g_i^T e = int J_i . E dV."""
    from .fem_driven_terms3d import DrivenBoundaryTerm3D

    class SheetTerm(DrivenBoundaryTerm3D):
        def __init__(self):
            self.label = 'sheets'
            self.moments = None

        def prepare(self, fem, omega):
            self.moments = np.stack([current.moments(fem) for current in currents])

        def matrix(self, omega):
            return None

        @property
        def n_excitations(self):
            return len(currents)

        def load(self, omega, excitation):
            return 1j * omega * MU0 * self.moments[excitation]

        def wave_amplitudes(self, omega, e, excitation):
            values = self.moments @ e
            if excitation is not None:
                values[excitation] -= 1.0
            return values

    return SheetTerm()


def _column_scattering(shear, gyration):
    """((4, 4) S + identity of the sheets (a_x, a_y, b_x, b_y), sheet area, system.symmetric) of the uniform column."""
    from ...fem.mesh3d import structured_box_mesh
    from .fem_driven3d import VolumeCurrent3D
    length, shell = _WINDOW_CELLS * _STEP, _SHELL_CELLS * _STEP
    across = np.linspace(0.0, 2.0 * _STEP, 3)
    along = np.linspace(-shell, length + shell, _WINDOW_CELLS + 2 * _SHELL_CELLS + 1)
    mesh = structured_box_mesh(across, across, along, window=(0.0, 0.0, 0.0, across[-1], across[-1], length))
    faces = {**{f'{axis}_{side}': 'periodic' for axis in 'xy' for side in ('lo', 'hi')}, 'z_lo': 'cpml', 'z_hi': 'cpml'}
    fem = _uniform_physics(mesh, faces, (_EPS,) * 3, shear, gyration, npml=_SHELL_CELLS)
    cells = np.floor(mesh.centroids()[:, 2] / _STEP)
    fem.add_boundary_term(_sheet_term([VolumeCurrent3D(cells == cell, direction, label=f'sheet{cell}{axis}')
                                       for cell in _SHEETS
                                       for axis, direction in (('x', (_DENSITY, 0.0, 0.0)),
                                                               ('y', (0.0, _DENSITY, 0.0)))]))
    s = np.asarray(fem.solve_driven(_OMEGA).scattering.s)
    return s + np.eye(4), across[-1] ** 2, fem.driven_system(_OMEGA).symmetric


def _transfer(shear, gyration, area):
    """(2, 2) closed form of int J_i . E dV between the sheets, i, j = x, y: D_z = 0 leaves eps' = eps_tt - eps_tz
    eps_zt / eps_zz; its eigenwaves V with n^2 = the eigenvalues; a sheet of width w in A -E'' - k^2 E = j omega mu0
    gives omega mu0 / (2 k) (J w sinc(k w / 2))^2 A e^{-j k d}. The same matrix for both directions of travel."""
    tensor = _EPS * np.eye(3) + _tensor(shear, gyration)
    transverse = tensor[:2, :2] - np.outer(tensor[:2, 2], tensor[2, :2]) / tensor[2, 2]
    values, vectors = np.linalg.eig(transverse)
    k = np.sqrt(values.astype(np.complex128)) * _OMEGA / C0
    distance = (_SHEETS[1] - _SHEETS[0]) * _STEP
    sheet = 2.0 * _DENSITY * np.sin(0.5 * k * _STEP) / k
    waves = _OMEGA * MU0 / (2.0 * k) * sheet ** 2 * area * np.exp(-1j * k * distance)
    return vectors @ np.diag(waves) @ np.linalg.inv(vectors)


def _check_waves(_):
    checks, details = SubChecks(), {}
    for name, (shear, gyration) in _MEDIA.items():
        s, area, symmetric = _column_scattering(shear, gyration)
        expected = _transfer(shear, gyration, area)
        scale = np.max(np.abs(expected))
        upward, downward = s[2:, :2], s[:2, 2:]
        for label, measured in (('upward', upward), ('downward', downward)):
            checks.add_error(f'{name}_{label}', np.max(np.abs(measured - expected)) / scale, _WAVE_TOLERANCE)
        gyrotropic = any(gyration)
        checks.add(f'{name}_operator_symmetry_flag', bool(symmetric) != gyrotropic, bool(symmetric))
        largest = np.max(np.abs(s))
        partner = s if not gyrotropic else _column_scattering(shear, tuple(-g for g in gyration))[0]
        checks.add_error(f'{name}_reversed_magnetisation_transposes', np.max(np.abs(s - partner.T)) / largest,
                         _PAIR_RTOL)
        details[name] = {'E_y_over_E_x': [str(upward[1, 0] / upward[0, 0]), str(expected[1, 0] / expected[0, 0])]}
        if name == 'gyration':
            turned = upward[1, 0] / upward[0, 0]
            checks.add_bound('gyration_not_reciprocal', np.max(np.abs(s - s.T)) / largest, _NONRECIPROCAL_SHARE,
                             at_least=True)
    # the documented sense: E_x turns towards +y by -k0 d (sqrt(eps + g) - sqrt(eps - g)) / 2 for +g along z
    g = _MEDIA['gyration'][1][2]
    distance = (_SHEETS[1] - _SHEETS[0]) * _STEP
    angle = -0.5 * _OMEGA / C0 * distance * (math.sqrt(_EPS + g) - math.sqrt(_EPS - g))
    checks.add_error('documented_rotation_sense', abs(math.atan(turned.real) - angle) / abs(angle), 0.1,
                     angle=angle)   # E_y / E_x = tan(angle) up to the eigenwaves' unequal weights 1 / k
    return checks.result(**details)


# ---- em3d_fem_tensor_losses ----
def _check_losses(_):
    from dataclasses import replace

    from ...fem.dofs3d import nedelec_dofs_3d
    from ...fem.mesh3d import structured_box_mesh
    from ...materials.crystal_tensors import substrate_rotation
    from .fem_absorption3d import element_losses
    from .fem_driven3d import PointDipole3D
    from .fem_indicator3d import nedelec_error_indicator
    from .fem_tensor3d import tensor_materials
    checks, rng = SubChecks(), np.random.default_rng(_SEED)
    edges = np.linspace(0.0, _BOX, 3)
    mesh = structured_box_mesh(edges, edges, edges)
    walls = {f'{axis}_{side}': 'pec' for axis in 'xyz' for side in ('lo', 'hi')}
    diagonal = (2.4 - 0.05j, 2.1 - 0.08j, 2.7 - 0.1j)
    for label, shear, gyration in (('real', (0.3, -0.2, 0.1), (0.1, 0.2, -0.3)),
                                   ('complex', (0.3 - 0.02j, -0.2 + 0.01j, 0.1 - 0.03j),
                                    (0.1 - 0.02j, 0.2 + 0.03j, -0.3 - 0.01j))):
        fem = _uniform_physics(mesh, walls, diagonal, shear, gyration)
        fem.add_source(PointDipole3D((0.31 * _BOX, 0.42 * _BOX, 0.37 * _BOX), (0.3, -0.5, 0.8), 1.0))
        solve = fem.solve_driven(_OMEGA)
        delivered = float(sum(solve.source_powers.values()))
        losses = element_losses(fem, solve.solutions, solve.omega, solve.labels)
        checks.add_error(f'{label}_source_power_absorbed', abs(float(losses.electric[0]) / delivered - 1.0),
                         _BALANCE_RTOL, delivered=delivered)
        checks.add_error(f'{label}_element_sum', abs(float(losses.power.sum()) / delivered - 1.0), _BALANCE_RTOL)
    # one field in two frames: the points, a diagonal tensor per element and a gyration turned by R
    n = mesh.n_elements
    rotation = substrate_rotation(*_TURN)
    turned = replace(mesh, points=mesh.points @ rotation.T)
    coefficients = rng.standard_normal(nedelec_dofs_3d(mesh, 2).n_dofs) + 0j
    principal = np.where((mesh.centroids()[:, 0] < 0.5 * _BOX)[:, None], [2.0, 3.0, 4.0], [1.5, 1.5, 2.5])
    gyration = np.tile([0.2, -0.1, 0.4], (n, 1))
    tensors = np.einsum('ia,na,ja->nij', rotation, principal, rotation)
    nothing, everything = np.zeros(n, dtype=bool), np.ones(n, dtype=bool)
    for order in (1, 2):
        estimates = []
        for frame, eps, shear, axial in (
                (mesh, principal, None, gyration),
                (turned, np.einsum('nii->ni', tensors), np.stack([tensors[:, i, j] for i, j in _PLACES], axis=1),
                 gyration @ rotation.T)):
            dofs = nedelec_dofs_3d(frame, order)
            estimates.append(nedelec_error_indicator(
                dofs, [(coefficients[:dofs.n_dofs], _OMEGA, None, None)], eps.astype(np.complex128),
                np.ones(n, dtype=np.complex128), nothing, everything, tensor_materials(shear, axial, nothing)))
        checks.add_error(f'indicator_frame_independent_p{order}', max_relative_error(*estimates), _INDICATOR_RTOL)
    return checks.result()


# ---- em3d_fem_tensor_model ----
def _model_spec(material):
    """em_fdfd_3d frequency_domain in a closed PEC box (quadratic, builtin tetrahedra, cpu) filled with `material`, a
    one-cell volume current; derived integral of the electric energy density."""
    cell = _BOX / 3.0
    settings = {f'bc_{axis}_{side}': 'pec' for axis in 'xyz' for side in ('lo', 'hi')}
    return ModelSpec(
        title='Self-test: em_fdfd_3d closed box with a turned crystal',
        domain=DomainSpec(size_x=_BOX, size_y=_BOX, size_z=_BOX),
        geometry=[GeometrySpec('jbox', 'box', {'x0': 0.0, 'y0': cell, 'z0': cell, 'x1': cell, 'y1': 2.0 * cell,
                                               'z1': 2.0 * cell})],
        materials=[material],
        physics=[PhysicsSpec('em', 'em_fdfd_3d', settings={**settings, 'wavelength': _WAVELENGTH,
                                                           'discretization': 'quadratic'},
                             features=[FeatureSpec('src', 'volume_current', ['jbox'],
                                                   {'current_density_x': 0.0, 'current_density_y': 0.0,
                                                    'current_density_z': 1e9})])],
        mesh=MeshSpec(kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin'),
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': [_WAVELENGTH]}),
        derived_values=[DerivedValueSpec('energy', 'w_e', [], 'integral')])


def _crystal_values():
    """{eps_*: value} of the uniaxial tensor n_o^2 I + (n_e^2 - n_o^2) c c^T, optic axis c = (sin psi sin theta, cos psi
    sin theta, cos theta) in model axes for the Euler angles (phi, theta, psi)."""
    _, theta, psi = np.radians(_TURN)
    axis = np.array([math.sin(psi) * math.sin(theta), math.cos(psi) * math.sin(theta), math.cos(theta)])
    n_o, n_e = _INDICES
    tensor = n_o ** 2 * np.eye(3) + (n_e ** 2 - n_o ** 2) * np.outer(axis, axis)
    return {f"eps_{'xyz'[i]}{'xyz'[j]}": float(tensor[i, j]) for i in range(3) for j in range(i, 3)}


def _crystal_material():
    return MaterialSpec('crystal', selection=['all'],
                        dispersion=[{**lithium_niobate_entry(_TURN), 'refractive_index': list(_INDICES)}])


def _model_specs():
    values = _crystal_values()
    diagonal = {name: value for name, value in values.items() if name[-1] == name[-2]}
    return {'entry': _model_spec(_crystal_material()),
            'values': _model_spec(MaterialSpec('crystal', properties=values, selection=['all'])),
            'diagonal': _model_spec(MaterialSpec('crystal', properties=diagonal, selection=['all']))}


def _check_model(results_by_name):
    from ...core.model_check import STRICT
    from ...fem.mesh3d import structured_box_mesh
    from ...materials.crystal_tensors import crystal_properties
    from ...model.validate import validate
    from .fem_design3d import DesignSystems3D
    from .fem_tensor3d import refuse_tensor_face
    checks = SubChecks()
    expanded = crystal_properties({**lithium_niobate_entry(_TURN), 'refractive_index': list(_INDICES)})
    for name, value in _crystal_values().items():
        checks.add_relative(f'entry_{name}', expanded[name], value, 1e-12)
    checks.add('entry_without_index_sets_none', not any(
        name.startswith('eps_') and not name.startswith('eps_dc') for name in
        crystal_properties(lithium_niobate_entry(_TURN))))
    checks.add_raises('negative_index_refused', lambda: crystal_properties(
        {**lithium_niobate_entry(_TURN), 'refractive_index': [2.2, -1.0]}))
    energy = {name: float(run.summary()['derived']['energy']) for name, run in results_by_name.items()}
    checks.add_relative('entry_equals_values', energy['entry'], energy['values'], _ENTRY_RTOL)
    checks.add_bound('off_diagonal_entries_count', abs(energy['diagonal'] / energy['values'] - 1.0), _COUPLING_SHARE,
                     at_least=True)

    def errors(change):
        spec = copy.deepcopy(_model_spec(_crystal_material()))
        change(spec)
        return [issue.message for issue in validate(spec) if issue.level == 'error']

    messages = errors(lambda spec: None)
    checks.add('model_valid', not messages, messages)
    messages = errors(lambda spec: setattr(spec, 'mesh', MeshSpec(mode='uniform', dx=_BOX / 3.0)))
    checks.add('yee_grid_refused', any('Yee grid' in text for text in messages), messages)
    messages = errors(lambda spec: spec.physics[0].settings.update(bc_x_lo='symmetric'))
    checks.add('mirror_refused', any('mirror face' in text for text in messages), messages)

    # script-level backstops
    edges = np.linspace(0.0, _BOX, 3)
    mesh = structured_box_mesh(edges, edges, edges)
    walls = {f'{axis}_{side}': 'pec' for axis in 'xyz' for side in ('lo', 'hi')}
    mirrored = {**walls, 'x_lo': 'symmetric'}

    def assembled(faces, shear, gyration):
        return _uniform_physics(mesh, faces, (2.0, 2.2, 2.4), shear, gyration).driven_system(_OMEGA)

    checks.add_raises('mirror_shear_backstop', lambda: assembled(mirrored, (0.1, 0.0, 0.0), (0.0, 0.0, 0.0)))
    checks.add_raises('mirror_gyration_backstop', lambda: assembled(mirrored, (0.0, 0.0, 0.0), (0.0, 0.0, 0.1)))
    checks.add('mirror_keeps_own_axis', assembled(mirrored, (0.0, 0.0, 0.1), (0.1, 0.0, 0.0)) is not None)
    gyrotropic = _uniform_physics(mesh, walls, (2.0, 2.2, 2.4), (0.0, 0.0, 0.0), (0.0, 0.0, 0.1))
    checks.add_raises('face_backstop', lambda: refuse_tensor_face(STRICT, gyrotropic, np.arange(3), _OMEGA, 'port',
                                                                  key='port'))
    checks.add_raises('design_gyration_backstop', lambda: DesignSystems3D(gyrotropic, [0, 1]).system(_OMEGA))
    turned = _uniform_physics(mesh, walls, (2.0, 2.2, 2.4), (0.1, 0.0, 0.0), (0.0, 0.0, 0.0))
    checks.add_raises('design_shear_backstop', lambda: DesignSystems3D(turned, [0, 1]).system(_OMEGA))
    return checks.result(energy=energy)


FEM_TENSOR_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_tensor_blocks',
        label='em3d FEM: off-diagonal permittivity element blocks',
        description='CPU (script level, fem.assembly3d.nedelec_off_diagonal_blocks_3d, degrees 1 and 2) on 24 Kuhn '
                    'tetrahedra of both orientations, some with bent edges: random symmetric entries and gyration '
                    'vectors against the direct quadrature sum of W_i . T W_j with T_xy = s_xy + j g_z, T_yx = s_xy - '
                    'j g_z (cyclic), without and with a complex position-dependent stretch (det S S^-1 T S^-1), same '
                    'rule points (1e-11: round-off); a real symmetric part gives symmetric real blocks, a real '
                    'gyration Hermitian ones. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_blocks,
        max_wall_time=60.0),
    SelfTestCase(
        name='em3d_fem_tensor_waves',
        label='em3d FEM: plane waves in turned crystals and gyrotropic media vs closed form',
        description='CPU (script level, FEMPhysics3D.solve_driven, degree 2, host SuperLU): a uniform eps 2.25 column '
                    '(2 x 2 cells across, periodic; PML at both ends in the same medium) with x and y current sheets '
                    'in two planes 0.56 um apart at 1 um wavelength; the transfer matrix int J_i . E between them '
                    'against the closed form of the 2 x 2 transverse tensor eps_tt - eps_tz eps_zt / eps_zz (two '
                    'eigenwaves), both directions of travel, within 0.03 of its largest entry (mesh dispersion): g_z = '
                    '0.3 (Faraday rotation -k0 d (sqrt(eps + g) - sqrt(eps - g)) / 2 about +g, the same both ways: '
                    'non-reciprocal), eps_xy = 0.3, and eps_xz, eps_yz with g_x. S(g) = S(-g)^T, S = S^T without a '
                    'gyration (1e-9), S != S^T with g along the wave. error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_check_waves,
        max_wall_time=300.0),
    SelfTestCase(
        name='em3d_fem_tensor_losses',
        label='em3d FEM: losses and error indicator with full permittivity tensors',
        description='CPU (script level, degree 2, host SuperLU): a point dipole in a closed PEC box (48 tetrahedra) of '
                    'a lossy medium with real, then complex off-diagonal entries and gyration: the power delivered = '
                    'the sum of the element losses -(omega eps0 / 2) Im(E^H eps E) (1e-8). The error indicator of one '
                    'field with a diagonal tensor per half and a gyration equals that of the same mesh, tensors and '
                    'gyration turned by Euler angles (1e-9, degrees 1 and 2). error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_check_losses,
        max_wall_time=120.0),
    SelfTestCase(
        name='em3d_fem_tensor_model',
        label='em3d FEM: crystal entry with a refractive index, refusals of full tensors',
        description='CPU (model layer: em_fdfd_3d frequency_domain, builtin tetrahedra, 162 elements, quadratic): a '
                    'closed box filled with a uniaxial crystal turned by Euler angles, given as a crystal entry with '
                    'refractive_index and as the six values n_o^2 delta_ij + (n_e^2 - n_o^2) c_i c_j: the same '
                    'expansion (1e-12) and electric energy (1e-6), which the diagonal alone changes by > 1e-3. '
                    'Refusals: the Yee grid, a mirror face that is no symmetry of the tensor (kept: eps_yz and g_x at '
                    'an x face), port faces, a design region with a gyration or on elements of the crystal. error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=_model_specs,
        check=_check_model,
        max_wall_time=120.0),
)
