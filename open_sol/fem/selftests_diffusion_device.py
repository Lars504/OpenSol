"""Self-test of the device step of the FEM diffusion systems (fem.diffusion_device through step_on_device; gpu, specs()
empty): transients of two equal systems on small meshes, one stepped by `solve` (host vectors), one on the device, with
every load that changes in time, and the ownership rules of `values`."""
import numpy as np

from ..model.schema import SelfTestCase
from ..model.selftest_helpers import SubChecks
from .selftests_diffusion3d import _box_mesh
from .selftests_mesher import disc_mesh

_UM = 1e-6
_DISC_H = 0.2 * _UM                # element size of the 2 x 2 um disc window
_CONDUCTIVITY = (2.0, 0.7, 1.3)    # diagonal C per axis
_CAPACITY_OVER_DT = 2e13           # c / dt: c h^2 / (dt k) ~ 1 on both meshes (well conditioned, few CG steps)
_SOURCE = 4e13                     # element source density: changes u by ~1 per step
_ROBIN_H = 3e6
_FLUX = 2e6
_POINT_POWER = {2: 1.0, 3: 1e-6}   # moves u by ~1 (2D: per metre)
_STEPS = 6
_CHANGED_STEP = 3                  # boundary, held and point values change before this step
_WRITTEN_STEP = 5                  # the owner writes the field before this step
_CG_TOLERANCE = 1e-12
_RTOL = 1e-9                       # two solves to 1e-12 of the step's initial residual, condition ~1e2 at most


def _systems(name, make_solver):
    """(host-stepped system, device-stepped system) of a mesh variant, conditions and sources applied."""
    from .diffusion import EdgeCondition, FEMDiffusionSystem
    from .diffusion3d import FEMDiffusionSystem3D
    from .sampling3d import PointLocator3D
    kind, order, axisymmetric = _VARIANTS[name]
    systems = []
    for on_device in (False, True):
        if kind == 'triangles':
            # a ringed window (padding dofs), but for (r, z), whose window starts on the axis
            mesh = disc_mesh(_DISC_H, ring=not axisymmetric)
            system = FEMDiffusionSystem(mesh, order, make_solver(), backend='gpu', axisymmetric=axisymmetric)
        else:
            mesh = _box_mesh()   # one shell cell beyond z_hi
            system = FEMDiffusionSystem3D(mesh, order, make_solver(), backend='gpu')
        dimensions = mesh.points.shape[1]
        low, high = np.array(mesh.window[:dimensions]), np.array(mesh.window[dimensions:])
        relative = (mesh.centroids() - low) / (high - low)
        system.set_element_values(np.ones(mesh.n_elements, dtype=bool), 0.5)
        system.set_face_condition('x_lo', EdgeCondition('dirichlet', value=1.0))
        system.set_face_condition('x_hi', EdgeCondition('robin', h=_ROBIN_H, external=2.0))
        system.set_face_condition('y_lo', EdgeCondition('neumann', value=_FLUX))
        held = system.add_held(np.all((relative > 0.5) & (relative < 0.9), axis=1), 1.5)
        if dimensions == 2:
            node = int(np.argmin(np.hypot(*(mesh.points - (low + 0.3 * (high - low))).T)))
            point = (node,)
        else:
            elements, reference = PointLocator3D(mesh).locate((low + 0.3 * (high - low))[None, :])
            point = (elements[0], reference[0])
        system.add_point_source(*point, _POINT_POWER[dimensions])
        tensor = np.broadcast_to(np.diag(_CONDUCTIVITY[:dimensions]), (mesh.n_elements, dimensions, dimensions))
        system.assemble(tensor, capacity_over_dt=_CAPACITY_OVER_DT)
        system.device_steps = on_device
        systems.append((system, held, point))
    return systems


# name -> (mesh kind, order, axisymmetric)
_VARIANTS = {'triangles P1': ('triangles', 1, False), 'triangles P2': ('triangles', 2, False),
             'triangles P2 (r, z)': ('triangles', 2, True), 'tetrahedra P1': ('tetrahedra', 1, False),
             'tetrahedra P2': ('tetrahedra', 2, False)}


def _change_values(system, held, point):
    from .diffusion import EdgeCondition
    dimensions = system.mesh.points.shape[1]
    system.set_face_condition('x_lo', EdgeCondition('dirichlet', value=1.4), keep_sequence=True)
    system.set_face_condition('x_hi', EdgeCondition('robin', h=_ROBIN_H, external=0.3), keep_sequence=True)
    system.set_face_condition('y_lo', EdgeCondition('neumann', value=-0.5 * _FLUX), keep_sequence=True)
    system.set_held_value(held, 0.9)
    system.add_point_source(*point, _POINT_POWER[dimensions])


def _difference(found, expected) -> float:
    """Largest |found - expected| over the largest |expected|; a NaN on one side only gives inf."""
    lost = np.isnan(found) != np.isnan(expected)
    kept = ~np.isnan(expected)
    return np.inf if lost.any() else float(np.abs(found[kept] - expected[kept]).max() / np.abs(expected[kept]).max())


def _compare_transient(add, name, make_solver) -> dict:
    from ..core.backend import cp
    (host, host_held, host_point), (device, device_held, device_point) = _systems(name, make_solver)
    count = host.mesh.n_elements
    rng = np.random.default_rng(11)
    first, second = (rng.uniform(0.0, _SOURCE, count).astype(np.float32) for _ in range(2))
    centroids = cp.empty(count, dtype=cp.float32)
    fields, loads, reactions, on_device = 0.0, 0.0, 0.0, 0
    for step in range(1, _STEPS + 1):
        if step == _CHANGED_STEP:
            _change_values(host, host_held, host_point)
            _change_values(device, device_held, device_point)
        if step == _WRITTEN_STEP:
            for system in (host, device):
                system.values[system.free_ids()] *= 1.1
        scale = np.float32(1.0 + 0.3 * step)   # a source of t
        density = (scale * first).astype(np.float64) + second.astype(np.float64)
        host.solve(density)
        if device.step_on_device(cp.asarray(scale * first), cp.asarray(second)):
            on_device += 1
        else:
            device.solve(density)
        fields = max(fields, _difference(device.host_values, host.host_values))
        loads = max(loads, _difference(device._load, host._load))
        expected = np.array([host.face_flux(face) for face in ('x_lo', 'x_hi')])
        found = np.array([device.face_flux(face) for face in ('x_lo', 'x_hi')])
        reactions = max(reactions, _difference(found, expected))
    add(f'{name}: steps on the device', abs(on_device - (_STEPS - 1)), 0.0)   # all but the first
    add(f'{name}: field incl. ring / shell', fields, _RTOL)
    add(f'{name}: load', loads, _RTOL)
    add(f'{name}: face fluxes', reactions, 100.0 * _RTOL)   # small differences of the row sums
    device.centroid_values_on_device(3.0, centroids)
    add(f'{name}: centroids', _difference(centroids.get(), 3.0 + host.centroid_values()), 1e-6)   # float32
    return {'downloads': device.n_value_downloads, 'uploads': device.n_value_uploads}


def _check_ownership(add, make_solver) -> None:
    """A host array kept across a device step is unreadable and unwritable, host_values downloads once, `values` hands
    the field back to the host and an assembly keeps it."""
    from ..core.backend import cp
    _, (system, held, _) = _systems('triangles P1', make_solver)
    density = cp.full(system.mesh.n_elements, _SOURCE, dtype=cp.float32)
    system.solve(np.full(system.mesh.n_elements, 2.0 * _SOURCE))
    kept = system.values
    stepped = system.step_on_device(density, density)
    add('ownership: stepped', 0.0 if stepped else 1.0, 0.0)
    add('ownership: kept array is NaN', float(np.count_nonzero(~np.isnan(kept))), 0.0)
    try:
        kept[0] = 1.0
        refused = False
    except ValueError:
        refused = True
    add('ownership: kept array refuses writes', 0.0 if refused else 1.0, 0.0)
    field = system.host_values.copy()
    downloads = system.n_value_downloads
    add('ownership: one download', _difference(system.host_values, field) + system.n_value_downloads - downloads, 0.0)
    system.set_held_value(held, 0.25)   # both copies current: written in both, no download
    add('ownership: held value in both copies', _difference(system._device.values.get(), system.host_values), 0.0)
    system.step_on_device(density, density)
    field = system._device.values.get()
    system.operator_dirty = True
    dimensions = system.mesh.points.shape[1]
    system.assemble(np.broadcast_to(np.diag(_CONDUCTIVITY[:dimensions]), (system.mesh.n_elements, dimensions,
                                                                         dimensions)), _CAPACITY_OVER_DT)
    add('ownership: an assembly keeps the field', _difference(system.values, field), 0.0)
    refused = not system.step_on_device(density, density)
    add('ownership: first step of an assembly on the host', 0.0 if refused else 1.0, 0.0)


def _check_device_step(_):
    from ..solvers.cudss_factor import cudss_available
    from ..solvers.pcg import PCGSolver
    from ..solvers.sparse_direct import SparseDirectSolver
    checks = SubChecks()

    def cg():
        return PCGSolver(precision='double', tolerance=_CG_TOLERANCE, backend='gpu')

    details = {name: _compare_transient(checks.add_bound, name, cg) for name in _VARIANTS}
    _check_ownership(checks.add_bound, cg)
    if cudss_available():
        def add(label, value, bound):
            checks.add_bound(f'cuDSS {label}', value, bound)
        _compare_transient(add, 'triangles P2', lambda: SparseDirectSolver('cudss', backend='gpu'))
    else:
        details['cudss'] = 'skipped: nvmath-python (cuDSS) is not installed'
    return checks.result(transfers=details)


DIFFUSION_DEVICE_SELFTEST_CASES = (
    SelfTestCase(
        name='fem_diffusion_device_step', label='FEM: diffusion time step on the device vs the host',
        description=(f'{_STEPS} implicit-Euler steps of two equal gpu systems (pcg to {_CG_TOLERANCE:g}) on the '
                     'ringed 2 x 2 um disc mesh (P1, P2, and P2 axisymmetric without the ring) and on the graded 3 x 3 '
                     'x 3 Kuhn box with one shell cell (P1, P2): FEMDiffusionSystem[3D].solve with host vectors '
                     'against step_on_device (fem.diffusion_device), with a source of time, a Dirichlet, a Robin and a '
                     'Neumann face, held elements and a point source whose values all change before step '
                     f'{_CHANGED_STEP}, the field written by its owner before step {_WRITTEN_STEP}. Compared: the '
                     f'field with its ring / shell dofs and the load ({_RTOL:g}), the held and Robin face fluxes '
                     f'({100.0 * _RTOL:g}), the float32 centroid values (1e-6); every step but the first must take the '
                     'device. Then who owns the field: a host array kept across a device step reads NaN and refuses '
                     'writes, reads download once, an assembly keeps the field. With nvmath-python also triangles P2 '
                     'on a cuDSS factor. error = number of failed sub-checks, tolerance 0.'),
        specs=lambda: {}, check=_check_device_step, backends=('gpu',), max_wall_time=180.0),
)
