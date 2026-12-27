"""Profile nonlinear_solid_3d and nonlinear_solid on the gpu (device element kernels of finite_strain_kernels.py, cuDSS
tangents): clamped blocks of 12^3 Kuhn cubes (10368 tetrahedra) with J2 plasticity (P2, 4.7e4 dofs, 0.5 % strain),
neo-Hookean rubber (P2, 10 % stretch) and Norton creep (P1, 3 steps of 1 s), a plane-strain J2 strip (P2, about 2e4
triangles) and a small J2 block (4^3 cubes, 384 tetrahedra), 2 load steps each; estimated below 60 s (most of it the
P2 cuDSS factors). The kernel parts hold one upload and one download per force call (the only per-iteration transfers
beside the solve's rhs and solution). --warmup runs the small block once untimed (cuDSS load, kernel compiles).
--kernels instead times one force and one tangent of the kernels against the host evaluation (constitutive.py, the
fem.finite_strain[3d] assemblers) on the same random displacement and history at the same sizes, without a model run,
and prints both times, their ratio and the largest relative difference of force, tangent values and point states
(estimated below 60 s, the host complex-step tangents the most). Run from any folder:
python profiler_solver_nonlinear_solid.py [--kernels] [--warmup] [--no-cprofile]"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_harness import SOLVER_ROLE_PARTS, STUDY_PARTS, main  # noqa: E402

SIDE = 1e-3             # m: block edge
BLOCK_CELLS = 12        # Kuhn cubes per edge: 10368 tetrahedra
SMALL_CELLS = 4
STRIP = (2e-3, 1e-3)    # m
STRIP_CELL = 14e-6      # m
_J2 = {'material_model': 'j2_plasticity', 'yield_stress': 250e6, 'isotropic_hardening': 1e9, 'kinematic_hardening': 2e9}
_STEEL = {'youngs_modulus': 200e9, 'poisson_ratio': 0.3}
_RUBBER = {'youngs_modulus': 10e6, 'poisson_ratio': 0.45}


def _block(title, cells, order, settings, properties, top, duration=None):
    """A cube clamped at z_lo with the feature `top` on z_hi: stationary in 2 load steps, or `duration` [s] in 1 s
    steps."""
    from open_sol.model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY
    from open_sol.model.spec import FeatureSpec, StudySpec
    from open_sol.physics.mechanics.selftests_nonlinear_solid3d import _spec
    study = (StudySpec(type=STATIONARY_STUDY) if duration is None
             else StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}))
    return _spec(title, (SIDE, SIDE, SIDE), {'discretization': order, 'load_steps': 2, 'time_step': 1.0, **settings},
                 [FeatureSpec('base', 'fixed', ['z_lo']), top], properties, SIDE / cells, study)


def _pull(strain):
    from open_sol.model.spec import FeatureSpec
    return FeatureSpec('pull', 'displacement', ['z_hi'], {'u_x': 0.0, 'u_y': 0.0, 'u_z': strain * SIDE})


def _j2_block(cells):
    return _block(f'J2 block, {cells}^3 cubes', cells, 'quadratic', _J2, _STEEL, _pull(5e-3))


def _strip():
    from open_sol.model.schema import STATIONARY_STUDY
    from open_sol.model.spec import FeatureSpec, StudySpec
    from open_sol.physics.mechanics.selftests_nonlinear_solid import _spec
    return _spec('J2 strip, plane strain', STRIP, {'discretization': 'quadratic', 'load_steps': 2, **_J2},
                 [FeatureSpec('base', 'fixed', ['y_lo']),
                  FeatureSpec('pull', 'displacement', ['y_hi'], {'u_x': 0.0, 'u_y': 5e-3 * STRIP[1]})],
                 _STEEL, STRIP_CELL, StudySpec(type=STATIONARY_STUDY))


def _specs():
    from open_sol.model.spec import FeatureSpec
    load = FeatureSpec('load', 'boundary_load', ['z_hi'], {'t_x': 0.0, 't_y': 0.0, 't_z': 100e6})
    return {'j2_3d': _j2_block(BLOCK_CELLS),
            'neo_hookean_3d': _block('neo-Hookean block', BLOCK_CELLS, 'quadratic', {'material_model': 'neo_hookean'},
                                     _RUBBER, _pull(0.1)),
            'norton_creep_3d': _block('Norton creep block', BLOCK_CELLS, 'linear',
                                      {'material_model': 'norton_creep', 'creep_coefficient': 1e-28,
                                       'creep_exponent': 3.0}, _STEEL, load, duration=3.0),
            'j2_2d': _strip(), 'j2_3d_small': _j2_block(SMALL_CELLS)}


def _warmup_specs():
    return {'j2_3d_small': _j2_block(SMALL_CELLS)}


# ---- --kernels: one evaluation of the kernels against the host's on identical input ----
def _assembler(dimension, order, cells):
    """Assembler of a box (3D) or an axisymmetric strip (2D, r from 1 to 2 sides), every dof free."""
    import numpy as np
    from open_sol.fem.dofs import lagrange_dofs
    from open_sol.fem.dofs3d import lagrange_dofs_3d
    from open_sol.fem.finite_strain import FiniteStrainAssembler
    from open_sol.fem.finite_strain3d import FiniteStrainAssembler3D
    from open_sol.fem.mesh3d import structured_box_mesh
    from open_sol.fem.selftests_harmonic import _rectangle_mesh
    edges = np.linspace(0.0, SIDE, cells + 1)
    if dimension == 3:
        mesh = structured_box_mesh(edges, edges, edges)
        dofs = lagrange_dofs_3d(mesh, order)
        return FiniteStrainAssembler3D(dofs, np.ones(mesh.n_elements, dtype=bool),
                                       free=np.ones(3 * dofs.n_dofs, dtype=bool))
    dofs = lagrange_dofs(_rectangle_mesh(SIDE + edges, edges), order)
    return FiniteStrainAssembler(dofs, True, free=np.ones(2 * dofs.n_dofs, dtype=bool))


def _compare(label, assembler, model):
    """One line per case: host and kernel milliseconds of a force and of a tangent call, ratios, differences."""
    import numpy as np
    from open_sol.core.backend import cp
    from open_sol.physics.mechanics import constitutive
    from open_sol.physics.mechanics.finite_strain_kernels import FiniteStrainKernels
    from open_sol.physics.mechanics.selftests_finite_strain_kernels import (_MODELS, largest_difference,
                                                                            random_displacement)
    youngs, strain, constants = _MODELS[model]
    ones = np.ones(assembler.n_points)
    parameters = constitutive.Parameters(youngs_modulus=youngs * ones, poisson_ratio=0.3 * ones, **constants)
    kernels = FiniteStrainKernels(assembler, model, parameters)
    history = constitutive.initial_history(model, assembler.n_points)
    rng = np.random.default_rng(3)

    def timed(function):
        cp.cuda.get_current_stream().synchronize()
        start = time.perf_counter()
        result = function()
        cp.cuda.get_current_stream().synchronize()
        return result, 1e3 * (time.perf_counter() - start)

    for _ in range(2):   # the first pass compiles the kernels and leaves a history: only the second is reported
        displacement = random_displacement(rng, assembler.dofs.dof_points(), strain)

        def host_force():
            state = constitutive.evaluate(model, assembler.deformation(displacement), parameters, history, 1.0,
                                          want_tangent=False)
            return state, assembler.force(state[0])
        (state, force), host_force_ms = timed(host_force)
        host_data, host_tangent_ms = timed(lambda: assembler.tangent_data(state[1]()))
        device_force, force_ms = timed(lambda: kernels.force(displacement, 1.0))
        device_data, tangent_ms = timed(kernels.tangent_data)
        differences = {'force': largest_difference(device_force, force),
                       'tangent': largest_difference(cp.asnumpy(device_data), host_data)}
        kernels.commit()
        shown, cauchy = kernels.point_state()
        history = state[2]
        differences['state'] = max([largest_difference(cauchy, state[3])]
                                   + [largest_difference(shown[name], value) for name, value in history.items()])
    n_elements = sum(len(part.dofs) for part in assembler.kernel_parts())
    print(f'{label:<26}{n_elements:>9}{host_force_ms:>11.2f}{force_ms:>11.3f}{host_force_ms / force_ms:>8.1f}'
          f'{host_tangent_ms:>11.2f}{tangent_ms:>11.3f}{host_tangent_ms / tangent_ms:>8.1f}'
          + ''.join(f'{differences[name]:>10.1e}' for name in ('force', 'tangent', 'state')))


def compare_kernels():
    print(f"{'case':<26}{'elements':>9}{'force host':>11}{'kernel ms':>11}{'ratio':>8}{'tang. host':>11}"
          f"{'kernel ms':>11}{'ratio':>8}{'d force':>10}{'d tangent':>10}{'d state':>10}")
    for label, dimension, order, cells, model in (
            ('3D P2 J2', 3, 2, BLOCK_CELLS, 'j2_plasticity'), ('3D P2 neo-Hookean', 3, 2, BLOCK_CELLS, 'neo_hookean'),
            ('3D P2 Mooney-Rivlin', 3, 2, BLOCK_CELLS, 'mooney_rivlin'),
            ('3D P1 Norton creep', 3, 1, BLOCK_CELLS, 'norton_creep'),
            ('2D P2 axisymmetric J2', 2, 2, 100, 'j2_plasticity'),
            ('2D P1 Garofalo creep', 2, 1, 100, 'garofalo_creep'),
            ('3D P2 J2, small', 3, 2, SMALL_CELLS, 'j2_plasticity')):
        _compare(label, _assembler(dimension, order, cells), model)


PLANE = 'open_sol.physics.mechanics.nonlinear_solid:NonlinearSolidPhysics'
SOLID = 'open_sol.physics.mechanics.nonlinear_solid3d:NonlinearSolid3DPhysics'
SYSTEM = 'open_sol.physics.mechanics.system_fem:DirectElasticSystem'
KERNELS = 'open_sol.physics.mechanics.finite_strain_kernels:FiniteStrainKernels'
PARTS = STUDY_PARTS + SOLVER_ROLE_PARTS + tuple((f'{PLANE}.{method}', f'physics: {method}') for method in (
    '_assemble', '_increment', '_newton', '_commit', '_external', '_solve_tangent', '_ensure_outputs', '_point_state',
)) + tuple((f'{SOLID}.{method}', f'physics 3D: {method}') for method in (
    '_assemble', '_newton', '_ensure_outputs',
)) + tuple((f'{KERNELS}.{method}', f'kernels: {method}') for method in (
    '__init__', 'force', 'tangent_data', 'add_blocks', 'reduced_values', 'commit', 'point_state',
)) + tuple((f'{SYSTEM}.{method}', f'system: {method}') for method in (
    'solve_tangent_device', 'solve_tangent_reduced', '_tangent_solution',
)) + (
    ('open_sol.physics.mechanics.constitutive:evaluate', 'host route: constitutive.evaluate'),
    ('open_sol.fem.finite_strain:FiniteStrainAssembler.force', 'host route: 2D force'),
    ('open_sol.fem.finite_strain:FiniteStrainAssembler.tangent_data', 'host route: 2D tangent_data'),
    ('open_sol.fem.finite_strain3d:FiniteStrainAssembler3D.force', 'host route: 3D force'),
    ('open_sol.fem.finite_strain3d:FiniteStrainAssembler3D.tangent_data', 'host route: 3D tangent_data'),
    ('open_sol.fem.fixed_pattern:DevicePatternCsr.__init__', 'fixed pattern: DevicePatternCsr.__init__'),
)

if __name__ == '__main__':
    comparing = '--kernels' in sys.argv
    sys.argv = [argument for argument in sys.argv if argument != '--kernels']
    if comparing and not profiler_harness.CHECK_ONLY:
        compare_kernels()
    else:
        main('nonlinear_solid', PARTS, __doc__, case=None, specs=_specs, warmup_specs=_warmup_specs)
