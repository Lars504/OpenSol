"""Self-test of hall_effect in drift_diffusion (magnetic_transport) on what its analytic examples
(examples/semiconductor: analytic_hall_bars, analytic_magnetoconcentration_slab, analytic_corbino_two_carriers,
analytic_hall_bar_tetrahedra) leave out: the Jacobian, a pn junction at zero bias, the power balance of a junction in
a field and the refusals of the validation. Registered by definition.register."""
import numpy as np

from ...core.constants import TENSOR_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import DomainSpec, FeatureSpec, MeshSpec, ModelSpec, PhysicsSpec, SolverDefaultsSpec, StudySpec
from .selftests import _VT, DRIFT_DIFFUSION_TYPE_NAME, _rectangle, _silicon
from .selftests_statistics import (_SILICON, _dense, _difference_error, _label, _test_state, _triangle_mesh,
                                   _triangle_test_system)

_JACOBIAN_FIELD = (4.0, -7.0, 9.0)   # T; mu B up to ~1.2, of the size of the terms without a field
_JACOBIAN_TOLERANCE = 1e-5           # as semiconductor_jacobian_statistics (central differences)
_COLUMNS, _ROWS, _SPACING = 30, 8, 5e-8   # pn diode 1.5 x 0.4 um, junction in the middle
_DOPING = 1e22                       # 1/m^3 on each side
_DIODE_FIELD, _BIAS = 5.0, 0.6       # T, V
_BALANCE_TOLERANCE = 1e-7            # Newton tolerance 1e-10 and round-off of face sums


def _diode(voltage, flux_density):
    """A solved p | n diode on right triangles, contacts on the outer columns, in B along z."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .drift_diffusion_fem import FEMDriftDiffusionSystem
    mesh = _triangle_mesh(_COLUMNS, _ROWS, _SPACING, jitter=0.1)
    system = FEMDriftDiffusionSystem(mesh, _label, tolerance=1e-10, max_newton_iterations=100,
                                     linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    x, elements = mesh.centroids()[:, 0], mesh.n_elements
    length = _COLUMNS * _SPACING
    left = x < 0.5 * length
    system.add_doping(np.where(left, 0.0, _DOPING), np.where(left, _DOPING, 0.0))
    system.add_contact('anode', x < 1.2 * _SPACING, voltage)
    system.add_contact('cathode', x > length - 1.2 * _SPACING, 0.0)
    system.hall_features.append([np.ones(elements, dtype=bool), (1.1, 0.8), (0.0, 0.0, flux_density)])
    materials = {name: np.full(elements, value) for name, value in {
        'eps_dc_xx': 11.7, 'eps_dc_yy': 11.7, 'mobility_n': 0.135, 'mobility_p': 0.048, 'lifetime_n': 1e-9,
        'lifetime_p': 1e-9, 'radiative_recombination': 0.0, **_SILICON}.items()}
    system.set_inputs(materials, np.zeros(elements), _VT)
    system.solve()
    return system


def _refusals(checks):
    """The validation errors of hall_effect, one model each (no build)."""
    from ...model.schema import get_registry
    from ...model.validate import validate
    size = 1e-6
    for name, text, flux, extra, kind in (
            ('in_plane_field', 'planar 2D', {'B_x': 1.0}, (), TRIANGLE_MESH),
            ('field_mobility', 'field_dependent_mobility', {'B_z': 1.0},
             (FeatureSpec('saturation', 'field_dependent_mobility', ['all'], {}),), TRIANGLE_MESH),
            ('mirror', 'mirror plane', {'B_z': 1.0}, (FeatureSpec('half', 'symmetry', ['y_lo']),), TRIANGLE_MESH),
            ('rectangular_cells', 'tensor mesh', {'B_z': 1.0}, (), TENSOR_MESH)):
        spec = ModelSpec(
            title='Self-test: refusals of the Hall effect', domain=DomainSpec(size_x=size, size_y=size),
            geometry=[_rectangle('left', 0.0, 0.1 * size, size)], materials=[_silicon(1e-6)],
            physics=[PhysicsSpec('device', DRIFT_DIFFUSION_TYPE_NAME, features=[
                FeatureSpec('contact', 'ohmic_contact', ['left'], {'voltage': 0.0}),
                FeatureSpec('hall', 'hall_effect', ['all'], flux), *extra])],
            meshes=[MeshSpec(name=kind, kind=kind, mode='uniform', dx=0.1 * size)],
            solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))
        messages = [issue.message for issue in validate(spec, get_registry()) if issue.level == 'error']
        checks.add(f'refuses_{name}', any(text in message for message in messages), value=messages)


def _check(results_by_name):
    from .carrier_models import BAND_EDGES, FERMI_DIRAC, CarrierModels
    from .drift_diffusion import COMPONENTS
    checks = SubChecks()
    for name, models, options, flux_density in (
            ('triangles_boltzmann', CarrierModels(), {}, (0.0, 0.0, _JACOBIAN_FIELD[2])),
            ('triangles_fermi_dirac', CarrierModels(FERMI_DIRAC, True, BAND_EDGES), {},
             (0.0, 0.0, _JACOBIAN_FIELD[2])),
            ('tetrahedra_fermi_dirac', CarrierModels(FERMI_DIRAC, True, BAND_EDGES), {'tetrahedra': True},
             _JACOBIAN_FIELD)):
        system = _triangle_test_system(models, hall=((1.0, 0.9), flux_density), **options)
        state, pinned = _test_state(system), system.pinned.ravel()
        generation = system.generation / system.scale
        _, values = system._coupled_system(state, generation)
        analytic = _dense(system, values, system.newton_layout, COMPONENTS, pinned)

        def coupled(flat, system=system, generation=generation):
            return system._coupled_system(flat.reshape(-1, COMPONENTS), generation, jacobian=False)[0].ravel()

        error, worst = _difference_error(analytic, coupled, state, pinned,
                                         np.tile([False, True, True], system.n_cells))
        checks.add_error(f'jacobian_{name}', error, _JACOBIAN_TOLERANCE, worst=[int(index) for index in worst])
    still = _diode(0.0, _DIODE_FIELD)
    for index, contact in enumerate(('anode', 'cathode')):
        currents = still.contact_currents(index)
        checks.add_error(f'no_current_at_zero_bias_{contact}',
                         max(abs(current) for current in currents) / still.contact_current_gross(index), 1e-10)
    forward, free = _diode(_BIAS, _DIODE_FIELD), _diode(_BIAS, 0.0)
    anode, cathode = (sum(forward.contact_currents(index)) for index in range(2))
    checks.add_error('current_balance', abs(anode + cathode) / abs(anode), _BALANCE_TOLERANCE)
    heat, _ = forward.heat_power()
    checks.add_relative('heat', float(np.sum(heat)), forward.terminal_power()[0], _BALANCE_TOLERANCE)
    # the field must do something: the forward current of a short diode changes by the magnetoresistance
    change = abs(anode / sum(free.contact_currents(0)) - 1.0)
    checks.add_bound('field_changes_current', change, 1e-3, at_least=True)
    _refusals(checks)
    return checks.result(anode_current=anode, relative_change=change, newton_iterations=forward.newton_iterations,
                         newton_iterations_without_field=free.newton_iterations)


HALL_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_hall_jacobian_junction', label='Drift-diffusion: Hall effect in a pn junction',
        description=('hall_effect on element meshes. (1) The coupled Newton Jacobian against central differences on '
                     'the small jittered heterojunction plates of semiconductor_jacobian_statistics: triangles '
                     '(Boltzmann, Fermi-Dirac with incomplete ionisation) and tetrahedra with an '
                     'oblique field, mu B up to ~1 '
                     f'(tolerance {_JACOBIAN_TOLERANCE:g}). (2) A pn diode ({_COLUMNS * _SPACING * 1e6:g} x '
                     f'{_ROWS * _SPACING * 1e6:g} um, {_DOPING:g} 1/m^3 each side) in {_DIODE_FIELD:g} T: no current '
                     f'at zero bias (1e-10 of the gross contact currents); at {_BIAS:g} V equal currents in and out '
                     f'and heat = sum V I ({_BALANCE_TOLERANCE:g}), and a current that differs from the one without '
                     'field. (3) Validation refuses a flux density in the plane, field_dependent_mobility beside it, '
                     'a mirror plane and rectangular cells. error = number of failed sub-checks, tolerance 0.'),
        specs=no_runs, check=_check),
)
