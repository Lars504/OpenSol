"""Self-tests of the absorbed power of the driven tetrahedral Nedelec solve (fem_absorption3d): the element-exact loss
of a projected constant field against the closed form, the em_power_balance identity in a closed lossy box with an
impedance wall and in a PML box, and the em_fdfd_3d -> heat chain (em_heat_joule, absorbed_power_total, the
absorbed_power output) in a frequency_domain study."""
import math

import numpy as np

from ...core.constants import EPS0, TETRAHEDRON_MESH
from ...model.schema import FREQUENCY_DOMAIN_STUDY, SelfTestCase
from ...model.selftest_helpers import failed_count_result
from ...model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec,
                           MeshSpec, ModelSpec, PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_fem_driven3d import _OMEGA, _RECIPROCITY_CELLS, _WAVELENGTH, _box_physics, _probes_at

# ---- em3d_fem_absorbed_power (script level, CPU) ----
_CONSTANT_FIELD = (1.0 + 0.5j, -0.3 + 0.2j, 0.7j)   # E0 [V/m] projected onto the degree-2 space (reproduced exactly)
_CONSTANT_RTOL = 1e-9         # per-element density vs (omega eps0 / 2) sum_c (-Im eps_c) |E0_c|^2 (projection round-off)
_BALANCE_RTOL = 1e-9          # em_power_balance residual of a direct solve (closed box: element integrals vs operator)
_SURFACE_RTOL = 1e-12         # booked impedance-wall loss vs SurfaceImpedance3D.record (same T, same field)
_WALL_IMPEDANCE = 30.0 + 10.0j   # Z_s [ohm] of the x_hi impedance wall


def _check_absorbed_power(_):
    """(1) constant field: the L2 projection of E0 (M x = int W . E0, exact: constants are in the space) gives per
    element (omega eps0 / 2) sum_c (-Im eps_c) |E0_c|^2 (anisotropic lossy half) and no magnetic loss (curl 0);
    (2) closed box (pec faces, x_hi a pmc face with an impedance wall, lossy dielectric half, lossy magnetic corner,
    a dipole): source power = electric + magnetic + wall losses (em_power_balance, no PML: the element integrals
    against the assembled operator), the wall's booked loss = its recorded loss; (3) the PML box: balance with the
    out-flow (assembled volume power minus the window losses) > 0."""
    import scipy.sparse.linalg

    from ...fem.assembly3d import assemble_nedelec_3d
    from .fem_absorption3d import element_losses, power_balance_record
    from .fem_driven3d import PointDipole3D, VolumeCurrent3D
    from .fem_surface_terms3d import SurfaceImpedance3D

    checks, details = {}, {}
    closed = {'x_lo': 'pec', 'y_lo': 'pec', 'z_lo': 'pec', 'x_hi': 'pmc', 'y_hi': 'pec', 'z_hi': 'pec'}
    physics = _box_physics((_RECIPROCITY_CELLS,) * 3, closed)
    # (1) constant field
    field = np.asarray(_CONSTANT_FIELD, dtype=np.complex128)
    moments = VolumeCurrent3D(np.ones(physics.mesh.n_elements, dtype=bool), field).current_moments(physics)
    mass = assemble_nedelec_3d(physics.dofs, None, 1.0)[1]
    projected = scipy.sparse.linalg.spsolve(mass.tocsc().astype(np.complex128), moments)
    losses = element_losses(physics, projected, _OMEGA, ('field',))
    eps = physics.element_materials(_OMEGA)[0]
    expected = 0.5 * _OMEGA * EPS0 * (-eps.imag) @ (np.abs(field) ** 2)
    density = losses.density(0, physics.mesh.volumes())
    checks['constant_density'] = (float(np.max(np.abs(density - expected)) / np.max(np.abs(expected))),
                                  _CONSTANT_RTOL)
    checks['constant_no_magnetic'] = (abs(float(losses.magnetic[0])) / float(losses.electric[0]), _CONSTANT_RTOL)
    # (2) closed lossy box with an impedance wall
    wall = SurfaceImpedance3D('wall', outer_faces=('x_hi',), surface_impedance=_WALL_IMPEDANCE)
    physics.add_boundary_term(wall)
    position, direction = _probes_at(0.6e-6)[0]
    physics.add_source(PointDipole3D(position, direction, 1.0, label='dipole'))
    solve = physics.solve_driven(_OMEGA)
    losses = element_losses(physics, solve.solutions, solve.omega, solve.labels, physics.boundary_terms)
    record = power_balance_record(losses, solve, physics.pml.active)
    wall.record(physics, solve)
    recorded = wall.losses[float(solve.omega)]['sources']
    checks['closed_balance'] = (record.get('residual', math.inf), _BALANCE_RTOL)
    checks['wall_loss'] = (abs(float(losses.surface[0]) - recorded) / abs(recorded), _SURFACE_RTOL)
    checks['closed_all_losses'] = (0.0 if min(losses.electric[0], losses.magnetic[0], losses.surface[0]) > 0.0
                                   else 1.0, 0.5)
    details['closed'] = record.get('terms')
    # (3) PML box (pec lo faces, cpml hi faces)
    open_faces = {'x_lo': 'pec', 'y_lo': 'pec', 'z_lo': 'pec', 'x_hi': 'cpml', 'y_hi': 'cpml', 'z_hi': 'cpml'}
    shell = _box_physics((_RECIPROCITY_CELLS,) * 3, open_faces)
    shell.add_source(PointDipole3D(position, direction, 1.0, label='dipole'))
    solve = shell.solve_driven(_OMEGA)
    losses = element_losses(shell, solve.solutions, solve.omega, solve.labels, shell.boundary_terms)
    record = power_balance_record(losses, solve, shell.pml.active)
    checks['pml_balance'] = (record.get('residual', math.inf), _BALANCE_RTOL)
    checks['pml_out_flow'] = (0.0 if record.get('terms', {}).get('power_out', 0.0) > 0.0 else 1.0, 0.5)
    details['pml'] = record.get('terms')
    return failed_count_result(checks, details)


# ---- em3d_fem_absorbed_heat_chain (model layer, CPU) ----
_CHAIN_SIDE = 0.6e-6              # closed PEC box [m]
_CHAIN_CELL = 0.1e-6              # builtin tetrahedra mesh cell [m]
_CHAIN_SIGMA = 1e4                # absorber conductivity [S/m] (Im eps_r ~ -0.6 at 1 um)
_CHAIN_CURRENT = 1e9              # volume current density [A/m^2] in the source box
_CHAIN_T0 = 300.0                 # held outer temperature [K]
_CHAIN_RTOL = 1e-6                # absorbed total vs delivered power, field integral vs total (closed box: all of it)


def _chain_spec():
    """em_fdfd_3d in a closed PEC box (quadratic, builtin tetrahedra) with an absorber block (sigma_e) and a volume
    current box in vacuum, heat on the same mesh (every outer face held at T0), em_heat_joule; frequency_domain at one
    wavelength (the coupled wavelength scan), absorbed_power_total over the whole model, derived integral of
    absorbed_power and max T."""
    side, cell = _CHAIN_SIDE, _CHAIN_CELL
    faces = [f'{axis}_{end}' for axis in 'xyz' for end in ('lo', 'hi')]
    return ModelSpec(
        title='Self-test: em_fdfd_3d absorbed power heats a block on tetrahedra',
        domain=DomainSpec(size_x=side, size_y=side, size_z=side),
        geometry=[GeometrySpec('block', 'box', {'x0': 2 * cell, 'y0': 2 * cell, 'z0': 2 * cell, 'x1': 4 * cell,
                                                'y1': 4 * cell, 'z1': 4 * cell}),
                  GeometrySpec('jbox', 'box', {'x0': cell, 'y0': cell, 'z0': cell, 'x1': 2 * cell, 'y1': 2 * cell,
                                               'z1': 2 * cell})],
        materials=[MaterialSpec('vacuum', properties={'eps_r': 1.0, 'k': 1.0}, selection=['all']),
                   MaterialSpec('absorber', properties={'eps_r': 2.0, 'sigma_e': _CHAIN_SIGMA, 'k': 1.0},
                                selection=['block'])],
        physics=[PhysicsSpec('em', 'em_fdfd_3d',
                             settings={**{f'bc_{face}': 'pec' for face in faces}, 'wavelength': _WAVELENGTH,
                                       'discretization': 'quadratic'},
                             features=[FeatureSpec('src', 'volume_current', ['jbox'],
                                                   {'current_density_x': 0.0, 'current_density_y': 0.0,
                                                    'current_density_z': _CHAIN_CURRENT}),
                                       FeatureSpec('absorbed', 'absorbed_power_total', [])]),
                 PhysicsSpec('heat', 'heat', settings={'T0': _CHAIN_T0},
                             features=[FeatureSpec('held', 'temperature', faces, {'temperature': _CHAIN_T0})])],
        couplings=[CouplingSpec('joule', 'em_heat_joule', 'em', 'heat')],
        mesh=MeshSpec(kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin'),
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': [_WAVELENGTH]}),
        derived_values=[DerivedValueSpec('Q_total', 'absorbed_power', [], 'integral'),
                        DerivedValueSpec('T_max', 'T', [], 'max')])


def _check_chain(results_by_name):
    """Closed PEC box: absorbed total (sources column) = delivered source power; the absorbed_power integral = the
    total; the block heats (max T > T0)."""
    run = results_by_name['chain']
    absorbed = float(np.asarray(run.result('em', 'absorbed')['series']['sources'])[0])
    delivered = float(np.asarray(run.result('em', 'src')['series']['power'])[0])
    derived = {key: float(value) for key, value in run.summary()['derived'].items()}
    return failed_count_result(
        {'absorbed_vs_delivered': (abs(absorbed / delivered - 1.0) if delivered > 0.0 else math.inf, _CHAIN_RTOL),
         'field_integral': (abs(derived['Q_total'] / absorbed - 1.0) if absorbed > 0.0 else math.inf, _CHAIN_RTOL),
         'heated': (0.0 if derived['T_max'] > _CHAIN_T0 else 1.0, 0.5)},
        {'absorbed': absorbed, 'delivered': delivered, 'derived': derived})


FEM_ABSORPTION_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_absorbed_power',
        label='em3d FEM: absorbed power integrals and power balance',
        description='CPU (script level, fem_absorption3d.element_losses, degree 2, host SuperLU) on the 0.6 um Kuhn '
                    'box of em3d_fem_driven_reciprocity (anisotropic lossy half, lossy magnetic corner): the L2 '
                    'projection of a constant complex E0 gives per element (omega eps0 / 2) sum_c (-Im eps_c) '
                    '|E0_c|^2 (1e-9) and no magnetic loss; a closed box (pec faces, x_hi a 30 + 10j ohm impedance '
                    'wall) driven by a point dipole: em_power_balance residual <= 1e-9 (source power = electric + '
                    'magnetic + wall losses: the element integrals against the assembled operator), the wall loss '
                    'booked on its elements = its recorded loss (1e-12), every loss > 0; the PML-shell box: residual '
                    '<= 1e-9 with a positive out-flow. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_absorbed_power,
        max_wall_time=300.0),
    SelfTestCase(
        name='em3d_fem_absorbed_heat_chain',
        label='em3d FEM: absorbed power heats a block (em_heat_joule on tetrahedra)',
        description='CPU (model layer: em_fdfd_3d frequency_domain on a builtin tetrahedra mesh, quadratic Nedelec, '
                    'heat on the same mesh, em_heat_joule: the coupled wavelength scan through the settable omega): '
                    'a closed 0.6 um PEC box with an eps 2, sigma_e 1e4 S/m block and a one-cell volume_current box; '
                    'absorbed_power_total (whole model, sources column) equals the delivered source power and the '
                    'derived integral of absorbed_power equals that total (1e-6: every delivered watt is absorbed '
                    'in a closed lossless-walled box) and the heat maximum lies above the held 300 K. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {'chain': _chain_spec()},
        check=_check_chain,
        max_wall_time=600.0),
)
