"""Self-test of the device assembly of the driven tetrahedral Nedelec operator (fem_device3d) against the host assembly
on the same cuDSS back end: matrices, row scales, solutions and power balances over a small sweep of every kernel
variant (PML shell, dispersive, anisotropic and magnetic media, PEC blocks, Bloch phases, surface terms, port borders);
operator_differences is shared with the profiler."""
import math

import numpy as np

from ...core.constants import C0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, skip_without_cudss
from .selftests_fem_driven3d import _RECIPROCITY_SIDE, _box_physics, _probes_at

_WAVELENGTH = 1e-6
_OMEGA = 2.0 * math.pi * C0 / _WAVELENGTH
_SWEEP = (1.0, 1.04, 1.1)         # omega / _OMEGA of every box
# largest |R (S_device - S_host) R| over the largest |R S_host R| (R: the host row scale, so entries are O(1)): sums of
# ~20 element blocks per entry in another order, ~30 float64 round-offs (3e-15); a wrong sign, factor or slot is O(1)
_MATRIX_RTOL = 1e-12
_SCALE_RTOL = 1e-12               # row scale, element by element (sums of the same diagonals)
_SOLUTION_RTOL = 1e-8             # two direct solves of matrices equal to round-off (condition of the small boxes)
_BOX_FACES = {'x_lo': 'pec', 'y_lo': 'pec', 'z_lo': 'pmc', 'x_hi': 'cpml', 'y_hi': 'cpml', 'z_hi': 'cpml'}
_PERIODIC_FACES = {'x_lo': 'periodic', 'x_hi': 'periodic', 'y_lo': 'periodic', 'y_hi': 'periodic', 'z_lo': 'pec',
                   'z_hi': 'cpml'}
_FILM_IMPEDANCE = 150.0 + 40.0j   # ohm, of the impedance surface on z_lo


def operator_differences(host_channel, device_channel) -> dict:
    """{'matrix', 'row_scale', 'pattern'} differences of two DrivenChannel3D at one omega, the second one's operator a
    DeviceDrivenOperator3D: largest equilibrated entry difference relative to the largest entry, largest relative
    difference of the row scale, 0 / 1 for equal / different CSR patterns (equal ones share a cuDSS plan)."""
    import cupy as cp
    import scipy.sparse
    host, scale, border = host_channel.operator, host_channel.row_scale, host_channel.border
    if border is not None:
        host, scale = border.bordered(host), np.concatenate([scale, border.row_scale])
    pencil = device_channel.operator.pencil
    values = cp.asnumpy(pencil.full_values(device_channel.operator.stored_values()))
    device = scipy.sparse.csr_matrix((values, pencil.indices, pencil.indptr), shape=host.shape)
    equilibrate = scipy.sparse.diags(scale)
    difference = equilibrate @ (device - host) @ equilibrate
    largest = np.abs((equilibrate @ host @ equilibrate).data).max()
    same = np.array_equal(host.indptr, pencil.indptr) and np.array_equal(host.indices, pencil.indices)
    return {'matrix': float(np.abs(difference.data).max(initial=0.0) / largest),
            'row_scale': float(np.max(np.abs(cp.asnumpy(device_channel.row_scale) / scale - 1.0))),
            'pattern': 0.0 if same else 1.0}


def _cudss():
    from ...solvers.sparse_direct import SparseDirectSolver
    return SparseDirectSolver('cudss', backend='gpu')


def _box(cells, faces, element_order, bloch_k=(0.0, 0.0, 0.0), film=False):
    """FEMPhysics3D on cuDSS of the Kuhn box of em3d_fem_driven_reciprocity: a dispersive lossy medium (one Lorentz-
    like pole) at y > 0.6 L, the anisotropic lossy half and magnetic corner of that box, a PEC block; one oblique
    dipole; film: an impedance surface on z_lo (pmc)."""
    from .fem3d import FEMPhysics3D
    from .fem_driven3d import PointDipole3D
    from .fem_surface_terms3d import SurfaceImpedance3D

    base = _box_physics(cells, faces, bloch_k=bloch_k)
    side = _RECIPROCITY_SIDE
    centroids = base.mesh.centroids() / side
    dispersive = centroids[:, 1] > 0.6
    middle = np.abs(centroids[:, :2] - 0.5) < 1.0 / 6.0
    pec = middle.all(axis=1) & (centroids[:, 2] > 2.0 / 3.0) & (centroids[:, 2] < 1.0)

    def materials(omega):
        eps, inverse_mu, _ = base.materials(omega)
        eps[dispersive] = 3.0 - (0.9 * _OMEGA) ** 2 / (omega ** 2 - 0.1j * _OMEGA * omega)
        return eps, inverse_mu, pec

    fem = FEMPhysics3D(base.mesh, base.boundary_config, materials=materials, element_order=element_order,
                       wavelength=_WAVELENGTH, linear_solver=_cudss())
    position, direction = _probes_at(side)[1]
    fem.add_source(PointDipole3D(position, direction, 1.0))
    if film:
        fem.add_boundary_term(SurfaceImpedance3D('film', outer_faces=('z_lo',), surface_impedance=_FILM_IMPEDANCE))
    return fem


def _guide():
    """The dielectric-loaded two-port PEC guide of the wave-port self-tests (a symmetric border) on cuDSS."""
    from .selftests_fem_ports3d import _SLAB, _fem, _guide_mesh, _port
    x0, x1, eps = _SLAB
    fem = _fem(_guide_mesh(), {'x_lo': 'pmc', 'x_hi': 'pmc'},
               lambda centroids: np.where((centroids[:, 0] > x0) & (centroids[:, 0] < x1), eps, 1.0))
    fem.linear_solver = _cudss()
    fem.add_boundary_term(_port('port1', 'x_lo'))
    fem.add_boundary_term(_port('port2', 'x_hi'))
    return fem


def _slab():
    """A glass half space between two periodic ports at oblique incidence (a nonsymmetric border, a Bloch phase that
    follows the wavelength) on cuDSS."""
    from .fem_floquet_ports3d import FloquetPort3D
    from .selftests_fem_floquet3d import _cell_physics
    fem = _cell_physics((0.4e-6, 0.4e-6), (2, 2), np.linspace(0.0, 0.4e-6, 5),
                        lambda centroids: np.where(centroids[:, 2] > 0.2e-6, 2.25, 1.0))
    fem.linear_solver = _cudss()
    fem.add_boundary_term(FloquetPort3D('bottom', 'z_lo', incident=True, angles=(30.0, 20.0)))
    fem.add_boundary_term(FloquetPort3D('top', 'z_hi'))
    return fem


def _compare(add, name, build, omegas):
    """Add the sub-checks of build() -> FEMPhysics3D solved over omegas by both routes: every solution column, the
    volume power of the sources, the operators prepared again on the kept device arrays, one pattern for the sweep."""
    from .fem_driven3d import prepare_driven_3d
    device, host = build(), build()
    host._device_assembly_allowed = False
    worst = {}
    for omega in omegas:
        device_solve, host_solve = device.solve_driven(omega), host.solve_driven(omega)
        errors = {'solution': float(np.max(np.linalg.norm(device_solve.solutions - host_solve.solutions, axis=0)
                                           / np.linalg.norm(host_solve.solutions, axis=0)))}
        if host_solve.sources_balance is not None:
            expected = host_solve.sources_balance['volume']
            errors['volume_power'] = abs(device_solve.sources_balance['volume'] / expected - 1.0)
        errors.update(operator_differences(prepare_driven_3d(host, omega),
                                           prepare_driven_3d(device, omega, device=device._device_driven())))
        worst = {key: max(worst.get(key, 0.0), value) for key, value in errors.items()}
    tolerances = {'matrix': _MATRIX_RTOL, 'row_scale': _SCALE_RTOL, 'pattern': 0.0}
    for key, value in worst.items():
        add(f'{name}_{key}', value, tolerances.get(key, _SOLUTION_RTOL))
    counters, assembly = device.work_counters(), device._device_assembly
    add(f'{name}_device_route', abs(counters['device_assemblies'] - 2 * len(omegas))
        + host.work_counters()['device_assemblies'], 0.0)
    add(f'{name}_patterns', math.inf if assembly is None else assembly.n_patterns - 1, 0.0)
    device.release()
    host.release()


def _check_device_assembly(_):
    """Every box, guide and slab of the module docstring (_compare); a kept channel stays on the host route."""
    from .selftests_fem_ports3d import _K0_TE10
    skipped = skip_without_cudss()
    if skipped is not None:
        return skipped
    checks = SubChecks()
    add = checks.add_error
    sweep = [factor * _OMEGA for factor in _SWEEP]
    bloch_k = 0.3 * 2.0 * math.pi / _RECIPROCITY_SIDE
    for order in (1, 2):
        _compare(add, f'box_degree_{order}', lambda: _box((3, 3, 3), _BOX_FACES, order, film=True), sweep)
        _compare(add, f'bloch_degree_{order}',
                 lambda: _box((3, 3, 3), _PERIODIC_FACES, order, bloch_k=(bloch_k, 0.0, 0.0)), sweep[:1])
    _compare(add, 'periodic', lambda: _box((3, 3, 3), _PERIODIC_FACES, 2), sweep[:1])   # phase 1: symmetric
    _compare(add, 'wave_ports', _guide, [_K0_TE10 * C0, 1.05 * _K0_TE10 * C0])
    _compare(add, 'periodic_ports', _slab, sweep[:2])
    kept = _box((3, 3, 3), _BOX_FACES, 1)
    kept.solve_driven(_OMEGA, keep_channel=True)
    add('kept_channel_on_host', kept.work_counters()['device_assemblies'], 0.0)
    kept.release()
    return checks.result()


FEM_DEVICE_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_device_assembly',
        label='em3d FEM: driven operator assembled on the device vs the host assembly',
        description='GPU (script level, FEMPhysics3D on double cuDSS; skipped without nvmath): the driven operator K - '
                    'k0^2 M + sum B summed by the element kernel against the numpy / numba host assembly, factorised '
                    'and solved by both over the same frequencies. A PML-backed box with a dispersive, an anisotropic '
                    'and a magnetic lossy medium, a PEC block and an impedance surface (degree 1 and 2, three '
                    'wavelengths), the box Bloch-periodic in x and y with and without a phase, two wave ports '
                    '(bordered system) and two periodic ports at oblique incidence (nonsymmetric border, the '
                    'phase following the wavelength): the equilibrated matrices and row scales within 1e-12 (summation '
                    'round-off), one CSR pattern, the solutions and the volume power within 1e-8, one kept pattern '
                    'per sweep; a solve that keeps its channel stays on the host assembly. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_device_assembly,
        backends=('gpu',),
        max_wall_time=600.0),
)
