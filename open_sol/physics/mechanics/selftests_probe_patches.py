"""Self-tests of the solid probes evaluated on their element patch (probe_patches.py): the recorded value of every
strain / stress / energy (and E / D) probe against the nodal array of the whole-mesh output pass at the same point,
after the temperature input has changed; triangles (definition registers the case) and tetrahedra (definition3d)."""
import math

import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import scaled_worst_result

# One static solve per variant on a small structured mesh of two materials (E x 3 and another alpha on one half: the
# probes sit on the interface, inside a half and on the boundary) with a temperature change growing along x, a uniform
# initial stress, a clamp and an oblique traction, so every output differs between the elements around a node. The
# records are float32 (6e-8 of the value) of an average summed in another order: 1e-6 of the component's largest nodal
# value; a missed or extra element, a raw element value or a wrong temperature gives > 1e-3.
_TOLERANCE = 1e-6
_YOUNGS, _POISSON, _DENSITY, _ALPHA = 70e9, 0.25, 2700.0, 2e-5
_INITIAL_STRESS = 3e7
_TRACTION = (2e7, 5e6, -8e6)
_SIZE = 1e-3


def _set_materials(domain, second, extra=None):
    """Two materials (mask second: 3 E, 0.4 alpha), an initial stress and the constant arrays of extra."""
    values = {'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON, 'rho': _DENSITY, 'alpha_xx': _ALPHA,
              'alpha_yy': _ALPHA, 'alpha_zz': _ALPHA, 'initial_stress_xx': _INITIAL_STRESS, **(extra or {})}
    materials = domain.materials
    materials.add_properties({name: 0.0 for name in values if name not in materials.property_names()})
    for name, value in values.items():
        materials.assign(name, None, value)
    materials.assign('youngs_modulus', second, 3.0 * _YOUNGS)
    for name in ('alpha_xx', 'alpha_yy', 'alpha_zz'):
        materials.assign(name, second, 0.4 * _ALPHA)


def _probe_errors(physics, probes, nodal_of) -> tuple:
    """(worst |recorded - whole-mesh nodal value| / the component's largest nodal value, its component): one step, then
    another temperature input (the pending outputs keep their solve's), then the whole-mesh arrays."""
    physics.step(0.0, math.inf)
    if physics.n_output_evaluations or not physics.n_probe_patch_evaluations:
        raise RuntimeError(f'the probes were not recorded on their patches ({physics.n_output_evaluations} whole-mesh '
                           f'output passes, {physics.n_probe_patch_evaluations} patch passes)')
    physics.inject_source('temperature_rise', np.full(physics.domain.n_elements, 80.0))
    worst, where = 0.0, ''
    for position, (probe, component) in enumerate(probes):
        nodal = nodal_of(component)
        expected = float(np.float32(physics._nodal_probe_value(position, nodal)))
        _, values = probe.get_data()
        scale = float(np.abs(nodal).max())
        error = abs(float(values[-1]) - expected) / (scale if scale > 0.0 else 1.0)
        error = error if math.isfinite(error) else math.inf
        if error > worst:
            worst, where = error, f'{component} at probe {position}'
    return worst, where


# ---- triangles ----
_VARIANTS_2D = {
    'plane_strain_p2': dict(discretization='quadratic'),
    'plane_stress_p1': dict(discretization='linear', out_of_plane='plane_stress'),
    'generalized_plane_strain_p2': dict(discretization='quadratic', out_of_plane='generalized_plane_strain'),
    'axisymmetric_p2': dict(discretization='quadratic', geometry='axisymmetric'),
    'green_lagrange_p2': dict(discretization='quadratic', geometric_nonlinearity=True)}


def _triangle_errors(settings) -> tuple:
    from ...fem.domain import TriangleDomain
    from ...fem.selftests_harmonic import _rectangle_mesh
    from .fields import ENERGY_DENSITY_FIELDS, OUTPUT_ARRAYS
    from .solver_fem import SolidMechanicsFEMPhysics
    mesh = _rectangle_mesh(np.linspace(0.0, _SIZE, 7), np.linspace(0.0, _SIZE, 6))
    domain = TriangleDomain(mesh, backend='cpu')
    physics = SolidMechanicsFEMPhysics(domain, **settings)
    centroids = mesh.centroids()
    _set_materials(domain, centroids[:, 0] > 0.5 * _SIZE)
    physics.hold_face('y_lo', 0.0, 0.0)
    physics.add_face_traction('y_hi', *_TRACTION[:2])
    physics.add_temperature_change(np.ones(mesh.n_elements, dtype=bool), 40.0 * centroids[:, 0] / _SIZE)
    points = np.array([[0.5, 0.4], [1.0 / 3.0, 0.6], [1.0, 1.0], [0.0, 0.2]]) * _SIZE   # nodes of the mesh
    nodes = [int(np.argmin(np.sum((mesh.points - point) ** 2, axis=1))) for point in points]
    probes = [(physics.add_node_probe(node, component), component) for node in nodes
              for component in OUTPUT_ARRAYS + ENERGY_DENSITY_FIELDS]
    return _probe_errors(physics, probes, lambda component: physics.fem_field(component)[1])


def _check_triangles(_):
    found = {name: _triangle_errors(settings) for name, settings in _VARIANTS_2D.items()}
    errors = {name: error for name, (error, _) in found.items()}
    return scaled_worst_result(errors, dict.fromkeys(errors, _TOLERANCE),
                               worst_probe={name: where for name, (_, where) in found.items()})


# ---- tetrahedra ----
_VARIANTS_3D = {'p2': dict(order=2), 'p1': dict(order=1), 'piezoelectric_p2': dict(order=2, piezoelectric=True),
                'green_lagrange_p2': dict(order=2, geometric_nonlinearity=True)}
_PIEZO = {'piezo_e33': 1.5, 'piezo_e31': -0.4, 'piezo_e15': 0.6, 'eps_dc_xx': 9.0, 'eps_dc_yy': 9.0, 'eps_dc_zz': 11.0}


def _tetrahedron_errors(settings) -> tuple:
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import structured_box_mesh
    from .solver_fem3d import SolidMechanicsFEMPhysics3D
    mesh = structured_box_mesh(*(np.linspace(0.0, size * _SIZE, count) for size, count in ((1.0, 5), (0.7, 3),
                                                                                          (0.5, 3))))
    domain = TetrahedronDomain(mesh, backend='cpu')
    piezoelectric = settings.get('piezoelectric', False)
    physics = SolidMechanicsFEMPhysics3D(domain, **settings)
    centroids = mesh.centroids()
    _set_materials(domain, centroids[:, 0] > 0.5 * _SIZE, _PIEZO if piezoelectric else None)
    physics.hold_face('z_lo', 0.0, 0.0, 0.0)
    physics.add_face_traction('z_hi', *_TRACTION)
    if piezoelectric:
        physics.add_face_electrode('ground', ('z_lo',), voltage=0.0)
        physics.add_face_electrode('drive', ('z_hi',), voltage=5.0)
    physics.add_temperature_change(np.ones(mesh.n_elements, dtype=bool), 40.0 * centroids[:, 0] / _SIZE)
    points = np.array([[0.5, 0.35, 0.25], [0.31, 0.22, 0.13], [0.52, 0.61, 0.44], [0.98, 0.69, 0.02]]) * _SIZE
    electric = tuple(name for name in physics.output_arrays if name.startswith('electric'))
    components = [name for name in physics.output_arrays if piezoelectric or name not in electric]
    probes = [(physics.add_probe_at(point, component), component) for point in points for component in components]
    return _probe_errors(physics, probes, lambda component: physics.lagrange_field(component)[1])


def _check_tetrahedra(_):
    found = {name: _tetrahedron_errors(settings) for name, settings in _VARIANTS_3D.items()}
    errors = {name: error for name, (error, _) in found.items()}
    return scaled_worst_result(errors, dict.fromkeys(errors, _TOLERANCE),
                               worst_probe={name: where for name, (_, where) in found.items()})


PROBE_PATCH_CASES_2D = (
    SelfTestCase(
        name='solid_fem_probe_patches',
        label='Solid probes on their element patch = the whole-mesh nodal averages (triangles)',
        description=('Every output and energy-density probe of a two-material strip with a temperature gradient and an '
                     'initial stress (plane strain, plane stress P1, generalized plane strain, axisymmetric, '
                     'Green-Lagrange), at nodes on the interface, inside, on the axis and at a corner: the value '
                     'recorded from the elements around the node against the nodal average of the whole-mesh output '
                     'pass, read after another temperature was injected (1e-6 of the largest nodal value: float32 '
                     'records). measured = error in tolerance units, tolerance 1.'),
        specs=lambda: {}, check=_check_triangles, backends=('cpu',)),
)

PROBE_PATCH_CASES_3D = (
    SelfTestCase(
        name='solid_fem3d_probe_patches',
        label='Solid probes on their element patch = the whole-mesh nodal averages (tetrahedra)',
        description=('Every output probe of a two-material block with a temperature gradient and an initial stress (P2,'
                     ' P1, piezoelectric with E / D, Green-Lagrange), at a node and inside elements: the value recorded '
                     "from the elements around the probed element's dofs against the interpolated nodal average of the "
                     'whole-mesh output pass, read after another temperature was injected (1e-6 of the largest nodal '
                     'value: float32 records). measured = error in tolerance units, tolerance 1.'),
        specs=lambda: {}, check=_check_tetrahedra, backends=('cpu',)),
)
