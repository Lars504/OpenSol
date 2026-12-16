"""Self-tests of the far field of the driven tetrahedral solve (fem_far_field3d): the surface radiation integrals fed
with the analytic dipole near field on a Kuhn box surface (free space and a PEC half-space by images; CPU, no solve),
and em_fdfd_3d frequency_domain models (gpu) of a z dipole in a PML box and above a PEC mirror: directivity 1.5,
sin^2 theta pattern, surface vs pattern-integral power, the delivered power, the two-dipole array pattern."""
import math

import numpy as np

from ...core.constants import C0, EPS0, ETA0, TETRAHEDRON_MESH
from ...model.schema import FREQUENCY_DOMAIN_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, max_relative_error
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from .selftests_fem_driven3d import (_DIPOLE_CELLS, _DIPOLE_PML_CELLS, _DIPOLE_SIDE, _FIELD_RTOL as _MODEL_FIELD_RTOL,
                                     _POWER_RTOL as _SOURCE_POWER_RTOL, dipole_position, field_point_errors,
                                     field_point_specs)

_WAVELENGTH = 1e-6
_OMEGA = 2.0 * math.pi * C0 / _WAVELENGTH
_K0 = _OMEGA / C0
_MOMENT = 1e-12                   # I l [A m]
# ---- em3d_fem_far_field_surface (CPU, analytic currents) ----
_SURFACE_SIDE = 1e-6              # box side [m]
_SURFACE_CELLS = 6                # Kuhn cells per side of the surface mesh
_SOURCE_OFFSET = (0.03e-6, -0.02e-6, 0.01e-6)   # dipole off the box centre [m]
_HEIGHT = 0.25e-6                 # dipole height over the PEC mirror z = 0 (lambda / 4)
_GRID = (37, 72)                  # (n_theta, n_phi)
_FIELD_RTOL = 1e-3                # far field from the surface integral vs the closed form / max |E_far|
_POWER_RTOL = 1e-3                # surface flux and pattern integral vs eta0 k^2 (I l)^2 / (12 pi)
_DIRECTIVITY_RTOL = 5e-3          # directivity maximum vs 1.5 (37 x 72 grid)
# ---- em3d_fem_far_field_model (gpu, model layer): the free-space box is em3d_fem_driven_dipole's ----
_MIRROR_HEIGHT_SIDE = 0.9e-6      # z size of the mirror model (z_lo antisymmetric)
_MIRROR_DX = 0.15e-6
# degree 2 at ~6 cells per wavelength; measured values (free / mirror) in the comments
_MODEL_DIRECTIVITY_RTOL = 0.1     # measured 0.045 / 0.062
_MODEL_PATTERN_TOLERANCE = 0.1    # max |U / U_max - analytic| on the xz cut, measured 0.074 / 0.011
_MODEL_POWER_RTOL = 6e-2          # surface flux vs pattern integral (0.021 / 0.025) and vs the delivered power (0.041)
_MODEL_ANALYTIC_RTOL = 0.1        # surface flux vs eta0 k^2 (I l)^2 / (12 pi), measured 0.059


# ---- closed forms ----
def dipole_fields(points, source, moment, omega):
    """(E, H) complex (p, 3) of a z current element I l = moment [A m] at source (textbook sign, exp(+j omega t)): p =
    I l / (j omega) z, E = e^{-jkR} / (4 pi eps0) [k^2 (n x p) x n / R + (3 n (n . p) - p)(1 / R^3 + j k / R^2)], H =
    C0 k^2 / (4 pi) (n x p) e^{-jkR} / R (1 + 1 / (j k R))."""
    k = omega / C0
    p = np.array([0.0, 0.0, moment / (1j * omega)])
    offsets = np.asarray(points, dtype=np.float64) - np.asarray(source, dtype=np.float64)
    r = np.linalg.norm(offsets, axis=1)[:, None]
    n = offsets / r
    n_dot_p = (n @ p)[:, None]
    phase = np.exp(-1j * k * r)
    e_field = phase / (4.0 * math.pi * EPS0) * (k ** 2 * (p - n * n_dot_p) / r
                                                + (3.0 * n * n_dot_p - p) * (1.0 / r ** 3 + 1j * k / r ** 2))
    h_field = C0 * k ** 2 / (4.0 * math.pi) * np.cross(n, p) * phase / r * (1.0 + 1.0 / (1j * k * r))
    return e_field, h_field


def dipole_far_field(directions, sources, moment, omega):
    """Complex (n_dir, 3) r E_far (e^{-jkr} removed) of z current elements at the sources (each (3,)): sum of k^2 / (4
    pi eps0) (r x p) x r e^{j k r . r0}."""
    k = omega / C0
    p = np.array([0.0, 0.0, moment / (1j * omega)])
    directions = np.asarray(directions, dtype=np.float64)
    transverse = p[None, :] - directions * (directions @ p)[:, None]
    total = np.zeros((len(directions), 3), dtype=np.complex128)
    for source in sources:
        total += np.exp(1j * k * (directions @ np.asarray(source)))[:, None] * transverse
    return k ** 2 / (4.0 * math.pi * EPS0) * total


def _array_directivity(height, n_theta=2001):
    """Maximum directivity of a z dipole at height h over a PEC plane (unfolded two-element array): U ~ sin^2 theta
    cos^2(k h cos theta), integrated numerically."""
    theta = np.linspace(0.0, math.pi, n_theta)
    pattern = np.sin(theta) ** 2 * np.cos(_K0 * height * np.cos(theta)) ** 2
    integral = 2.0 * math.pi * np.trapezoid(pattern * np.sin(theta), theta)
    return 4.0 * math.pi * float(pattern.max()) / integral


# ---- CPU: surface integrals with analytic currents ----
def _check_surface(_):
    """Free space: far field and powers of the analytic dipole currents on a closed Kuhn box surface; half-space: the
    z >= 0 half box without its z = 0 faces, an antisymmetric z mirror, the dipole and its image."""
    from ...fem.mesh3d import structured_box_mesh
    from ...fem.nedelec_faces3d import region_faces
    from .fem_far_field3d import surface_far_field, surface_power, theta_phi_grid
    checks = SubChecks()
    add = checks.add_bound
    edges = np.linspace(0.0, _SURFACE_SIDE, _SURFACE_CELLS + 1)
    mesh = structured_box_mesh(edges, edges, edges)
    surface = region_faces(mesh, np.ones(mesh.n_elements, dtype=bool))
    points, weights = surface.rule_points(6)
    normals = np.broadcast_to(surface.normals[:, None, :], points.shape).reshape(-1, 3)
    points, weights = points.reshape(-1, 3), weights.reshape(-1)
    source = np.full(3, 0.5 * _SURFACE_SIDE) + np.array(_SOURCE_OFFSET)
    e_field, h_field = dipole_fields(points, source, _MOMENT, _OMEGA)
    _, _, grid, grid_weights = theta_phi_grid(*_GRID)
    directions = grid.reshape(-1, 3)
    field = surface_far_field(points, normals, weights, e_field, h_field, _K0, ETA0, directions)
    expected = dipole_far_field(directions, [source], _MOMENT, _OMEGA)
    add('free_far_field', max_relative_error(field, expected), _FIELD_RTOL)
    analytic_power = ETA0 * _K0 ** 2 * _MOMENT ** 2 / (12.0 * math.pi)
    radiated = surface_power(normals, weights, e_field, h_field)
    intensity = np.sum(np.abs(field) ** 2, axis=1) / (2.0 * ETA0)
    far = float(np.sum(intensity * grid_weights.reshape(-1)))
    add('free_surface_power', abs(radiated / analytic_power - 1.0), _POWER_RTOL)
    add('free_pattern_power', abs(far / analytic_power - 1.0), 5.0 * _POWER_RTOL)
    add('free_directivity', abs(4.0 * math.pi * float(intensity.max()) / radiated / 1.5 - 1.0), _DIRECTIVITY_RTOL)
    # PEC half-space: half box z in [0, side], the z = 0 faces dropped, dipole at h and its image (same direction)
    upper = structured_box_mesh(edges, edges, np.linspace(0.0, _SURFACE_SIDE, _SURFACE_CELLS + 1))
    half = region_faces(upper, np.ones(upper.n_elements, dtype=bool))
    keep = np.flatnonzero(np.abs(half.normals[:, 2] + 1.0) > 1e-12)   # drop the outward -z faces (the mirror plane)
    half_points, half_weights = half.rule_points(6)
    count = half_points.shape[1]
    half_points, half_weights = half_points[keep].reshape(-1, 3), half_weights[keep].reshape(-1)
    half_normals = np.broadcast_to(half.normals[keep][:, None, :], (len(keep), count, 3)).reshape(-1, 3)
    raised = np.array([0.5 * _SURFACE_SIDE + _SOURCE_OFFSET[0], 0.5 * _SURFACE_SIDE + _SOURCE_OFFSET[1], _HEIGHT])
    image = raised * np.array([1.0, 1.0, -1.0])
    e_upper, h_upper = dipole_fields(half_points, raised, _MOMENT, _OMEGA)
    e_image, h_image = dipole_fields(half_points, image, _MOMENT, _OMEGA)
    e_half, h_half = e_upper + e_image, h_upper + h_image
    mirrored = surface_far_field(half_points, half_normals, half_weights, e_half, h_half, _K0, ETA0, directions,
                                 mirrors=((2, 0.0, -1),))
    expected_pair = dipole_far_field(directions, [raised, image], _MOMENT, _OMEGA)
    add('mirror_far_field', max_relative_error(mirrored, expected_pair), _FIELD_RTOL)
    pair_intensity = np.sum(np.abs(expected_pair) ** 2, axis=1) / (2.0 * ETA0)
    pair_power = float(np.sum(pair_intensity * grid_weights.reshape(-1)))
    add('mirror_surface_power', abs(surface_power(half_normals, half_weights, e_half, h_half, 1) / pair_power - 1.0),
        5.0 * _POWER_RTOL)
    return checks.result(faces=len(surface), points=len(points))


# ---- gpu: model layer ----
def _far_field_spec(mirror):
    """em_fdfd_3d vacuum box on builtin tetrahedra (quadratic), a z dipole_source and a far_field feature at
    _WAVELENGTH; mirror False: all faces cpml (3-cell shell), the dipole near the centre, E derived at the field points;
    True: z_lo antisymmetric (PEC plane), the dipole at _HEIGHT above it."""
    settings = {f'bc_{axis}_{side}': 'cpml' for axis in 'xyz' for side in ('lo', 'hi')}
    if mirror:
        size_z, dx = _MIRROR_HEIGHT_SIDE, _MIRROR_DX
        centre = 0.5 * _DIPOLE_SIDE
        position = (centre + 0.13 * dx, centre + 0.07 * dx, _HEIGHT)
        points, derived = [], []
        settings['bc_z_lo'] = 'antisymmetric'
    else:
        size_z, dx = _DIPOLE_SIDE, _DIPOLE_SIDE / _DIPOLE_CELLS
        position = dipole_position().tolist()
        points, derived = field_point_specs()
    settings.update(pml_cells=_DIPOLE_PML_CELLS, wavelength=_WAVELENGTH, discretization='quadratic')
    features = [FeatureSpec('src', 'dipole_source', selection=['src'],
                            params={'dipole_axis': 'z', 'current_moment': _MOMENT}),
                FeatureSpec('ff', 'far_field', selection=[],
                            params={'n_theta': _GRID[0], 'n_phi': _GRID[1], 'cut_plane': 'xz', 'n_angles': 360})]
    return ModelSpec(
        title=f"Self-test: far field of a driven z dipole on tetrahedra ({'PEC mirror' if mirror else 'free space'})",
        domain=DomainSpec(size_x=_DIPOLE_SIDE, size_y=_DIPOLE_SIDE, size_z=size_z),
        geometry=[*points, GeometrySpec('src', 'point', dict(zip('xyz', position)))],
        materials=[MaterialSpec('vacuum', properties={'eps_r': 1.0}, selection=['all'])],
        physics=[PhysicsSpec('em', 'em_fdfd_3d', settings=settings, features=features)],
        mesh=MeshSpec(kind=TETRAHEDRON_MESH, mode='uniform', dx=dx, mesher='builtin'),
        solver_defaults=SolverDefaultsSpec(backend='gpu'),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': [_WAVELENGTH]}),
        derived_values=derived)


def _model_specs():
    return {'free': _far_field_spec(False), 'mirror': _far_field_spec(True)}


def _check_model(results_by_name):
    """Free: directivity 1.5, cut pattern cos^2(angle) (= sin^2 theta on the xz cut), surface vs pattern power and vs
    the delivered (accepted) power, both vs the closed form, E at the field points vs the dipole field; mirror: the
    two-element array pattern and directivity, surface vs pattern power."""
    checks = SubChecks()
    add = checks.add_bound
    details = {}
    analytic_power = ETA0 * _K0 ** 2 * _MOMENT ** 2 / (12.0 * math.pi)
    for name in ('free', 'mirror'):
        result = results_by_name[name].result('em', 'ff')
        angles = np.asarray(result['angles'], dtype=np.float64)
        cut = np.asarray(result['power'], dtype=np.float64)[0]
        theta = 0.5 * math.pi - angles   # xz cut: angle from +x toward +z
        if name == 'free':
            expected = np.sin(theta) ** 2
            directivity = 1.5
        else:
            expected = np.sin(theta) ** 2 * np.cos(_K0 * _HEIGHT * np.cos(theta)) ** 2
            directivity = _array_directivity(_HEIGHT)
        radiated = float(np.asarray(result['radiated_power'])[0])
        far = float(np.asarray(result['radiated_power_far'])[0])
        add(f'{name}_pattern', float(np.max(np.abs(cut / cut.max() - expected / expected.max()))),
            _MODEL_PATTERN_TOLERANCE)
        add(f'{name}_directivity', abs(float(np.asarray(result['directivity_max'])[0]) / directivity - 1.0),
            _MODEL_DIRECTIVITY_RTOL)
        add(f'{name}_surface_vs_pattern_power', abs(far / radiated - 1.0), _MODEL_POWER_RTOL)
        details[name] = {'radiated_power': radiated, 'radiated_power_far': far,
                         'accepted_power': float(np.asarray(result['accepted_power'])[0]),
                         'directivity_max': float(np.asarray(result['directivity_max'])[0]),
                         'expected_directivity': directivity}
        if name == 'free':
            add('free_delivered_power', abs(radiated / details[name]['accepted_power'] - 1.0), _MODEL_POWER_RTOL)
            add('free_analytic_power', abs(radiated / analytic_power - 1.0), _MODEL_ANALYTIC_RTOL)
            add('free_source_power', abs(details[name]['accepted_power'] / analytic_power - 1.0), _SOURCE_POWER_RTOL)
            field_errors = field_point_errors(results_by_name[name], dipole_position())
            add('free_near_field', float(np.max(field_errors)) if np.all(np.isfinite(field_errors)) else math.inf,
                _MODEL_FIELD_RTOL)
            details[name]['field_errors'] = field_errors.tolist()
    details['analytic_power'] = analytic_power
    return checks.result(**details)


FEM_FAR_FIELD_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_far_field_surface',
        label='em3d FEM far field: surface integrals of analytic dipole currents',
        description='CPU, no solve: the analytic near field of a z current element (1e-12 A m, lambda 1 um) on the '
                    'faces of a 1 um Kuhn box (6 cells per side, degree-6 face rule) through '
                    'fem_far_field3d.surface_far_field: r E_far on a 37 x 72 (theta, phi) grid vs the closed form '
                    '(1e-3), surface flux vs eta0 k^2 (I l)^2 / (12 pi) (1e-3), pattern integral (5e-3), directivity '
                    '1.5 (5e-3); PEC half-space: the z >= 0 half box without its mirror faces, the dipole at lambda / '
                    '4 and its image, an antisymmetric z mirror: the two-dipole far field (1e-3) and the unfolded '
                    'surface flux vs the array pattern integral (5e-3). error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_check_surface,
        max_wall_time=60.0),
    SelfTestCase(
        name='em3d_fem_far_field_model',
        label='em3d FEM far field: driven dipole in a PML box and over a PEC mirror',
        description='GPU (model layer: em_fdfd_3d frequency_domain on builtin tetrahedra, quadratic, Automatic linear '
                    'cudss_mixed): a z dipole_source (1e-12 A m) with a far_field feature at lambda 1 um, in a 1.2 um '
                    'vacuum box (7 cells per side, 3-cell PML shell on every face) and at lambda / 4 over an '
                    'antisymmetric z_lo mirror (0.15 um cells): directivity 1.5 / the two-element array value '
                    '(0.1), the xz cut pattern vs sin^2 theta / sin^2 theta cos^2(k h cos theta) (0.1), surface '
                    'flux vs pattern integral (6e-2), free space also vs the delivered power (6e-2) and eta0 k^2 (I '
                    'l)^2 / (12 pi) (0.1); measured up to 0.062, 0.074, 0.025, 0.041 and 0.059 (the coarse mesh); free '
                    'space also the delivered power vs that closed form (0.1, measured 0.018) and E at four points '
                    '0.33-0.45 um from the source vs the full analytic dipole field (0.2 per point, measured 0.157). '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=_model_specs,
        check=_check_model,
        max_wall_time=900.0),
)
