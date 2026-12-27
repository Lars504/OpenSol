"""Self-tests of the device element kernels of the nonlinear solids (finite_strain_kernels.py), gpu only: force,
tangent, history and Cauchy stress of every kernel variant against the host evaluation (constitutive.py on the
fem.finite_strain[3d] assemblers), the refusals of a failed material point, and whole models of both physics types on
the gpu against the closed forms of their cpu cases. Registered by definition_nonlinear_solid."""
import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, skip_without_cudss, with_direct_node

_PHYSICS = 'structure'   # physics name of the wrapped cases' specs
_LENGTH = 1e-3           # box side [m]

# ---- nonlinear_solid_kernels_gpu: model -> (E [Pa], strain amplitude, model constants of constitutive.Parameters). J2:
# about ten times the yield strain; creep: trial stresses of some 100 MPa, creep strain steps comparable with the strain
_MODELS = {
    'neo_hookean': (10e6, 0.2, {}),
    'mooney_rivlin': (10e6, 0.2, {'c10': 0.4e6, 'c01': 0.1e6, 'bulk_modulus': 20e6}),
    'j2_plasticity': (200e9, 0.01, {'yield_stress': 250e6, 'isotropic_hardening': 1e9, 'kinematic_hardening': 2e9}),
    'norton_creep': (200e9, 0.003, {'creep_coefficient': 1e-28, 'creep_exponent': 3.0}),
    'garofalo_creep': (200e9, 0.003, {'creep_coefficient': 1e-4, 'creep_exponent': 3.0,
                                      'creep_reference_stress': 300e6}),
}
_TIME_STEPS = (1.0, 0.5)   # s: two committed increments (the second one starts from a history)
_WEIGHT = 0.7              # tangent scale of the comparison (generalised-alpha's 1 - alpha_f)
_BASE_SCALES = (2.0, 0.5)  # mass and damping scale of the comparison
_FREE_FRACTION = 0.8
# both sides evaluate the same float64 formulas in another order. Force and stress: ~100 eps of F (1e-16) over the
# strain (3e-3) of the small-strain models; tangents add the creep slope at a return converged to 1e-12
_FORCE_TOLERANCE = 1e-11
_TANGENT_TOLERANCE = 1e-9


def random_displacement(rng, points, strain) -> np.ndarray:
    """Flat displacement [m] of dof positions (n, d): random linear + sine field with |d u_i / d x_j| <= 1.3 strain."""
    low, extent = points.min(axis=0), float(np.ptp(points, axis=0).max())
    local = (points - low) / extent
    dimension = points.shape[1]
    linear, waves = rng.uniform(-1.0, 1.0, (2, dimension, dimension))
    phases = rng.uniform(0.0, 2.0 * np.pi, dimension)
    return (strain * extent * (local @ linear.T + 0.3 * np.sin(local @ waves.T + phases))).reshape(-1)


def largest_difference(value, reference) -> float:
    """max |value - reference| relative to max |reference| (inf for unequal shapes)."""
    value, reference = np.asarray(value), np.asarray(reference)
    if value.shape != reference.shape:
        return float('inf')
    return float(np.abs(value - reference).max(initial=0.0)) / max(float(np.abs(reference).max(initial=0.0)), 1e-300)


def _assemblers():
    """{label: assembler} with a random free mask and one extra group (three corner dofs of a few elements): 3D P1 / P2
    in two element chunks with some void elements, 2D P1 / P2 planar and axisymmetric (r from 1 to 2 box sides)."""
    from ...fem.dofs import lagrange_dofs
    from ...fem.dofs3d import lagrange_dofs_3d
    from ...fem.elasticity import vector_dofs
    from ...fem.finite_strain import FiniteStrainAssembler
    from ...fem.finite_strain3d import FiniteStrainAssembler3D
    from ...fem.mesh3d import structured_box_mesh
    from ...fem.selftests_harmonic import _rectangle_mesh
    rng = np.random.default_rng(5)
    edges = _LENGTH * np.linspace(0.0, 1.0, 7) ** 1.2
    box = structured_box_mesh(edges, edges[:6], edges)   # 1080 tetrahedra
    solid = np.ones(box.n_elements, dtype=bool)
    solid[-3:] = False
    assemblers = {}
    for order in (1, 2):
        dofs = lagrange_dofs_3d(box, order)
        free = rng.random(3 * dofs.n_dofs) < _FREE_FRACTION
        assemblers[f'3D P{order}'] = FiniteStrainAssembler3D(dofs, solid, free=free,
                                                             extra_groups=[dofs.element_dofs[:5, :3]])
    rectangle = _rectangle_mesh(_LENGTH + edges, edges[:5])
    for order in (1, 2):
        dofs = lagrange_dofs(rectangle, order)
        for axisymmetric in (False, True):
            free = rng.random(2 * dofs.n_dofs) < _FREE_FRACTION
            assemblers[f"2D P{order} {'axisymmetric' if axisymmetric else 'planar'}"] = FiniteStrainAssembler(
                dofs, axisymmetric, free=free, extra_groups=[vector_dofs(dofs.element_dofs[:5, :3])])
    return assemblers


def _compare_model(checks, label, assembler, model, rng):
    """Two increments of one model: every output of the kernels against the host's."""
    from ...core.backend import cp
    from . import constitutive
    from .finite_strain_kernels import FiniteStrainKernels
    youngs, strain, constants = _MODELS[model]
    elements = assembler.point_elements()
    parameters = constitutive.Parameters(youngs_modulus=youngs * (1.0 + 0.5 * (elements % 2)),
                                         poisson_ratio=0.3 + 0.05 * (elements % 3), **constants)
    kernels = FiniteStrainKernels(assembler, model, parameters)
    history = constitutive.initial_history(model, assembler.n_points)
    points = np.asarray(assembler.dofs.dof_points(), dtype=np.float64)
    extra_width = points.shape[1] * 3
    worst = {'force': 0.0, 'tangent': 0.0, 'reduced tangent': 0.0, 'state': 0.0}
    for time_step in _TIME_STEPS:
        displacement = random_displacement(rng, points, strain)
        first, moduli, trial, cauchy = constitutive.evaluate(model, assembler.deformation(displacement), parameters,
                                                             history, time_step, want_tangent=False)
        worst['force'] = max(worst['force'], largest_difference(kernels.force(displacement, time_step),
                                                                assembler.force(first)))
        host = assembler.tangent_data(moduli(), scale=_WEIGHT)
        peak = float(np.abs(host).max())
        mass, damping = 0.1 * peak * rng.standard_normal((2, host.size))
        kernels.set_dynamic_matrices(mass, damping)
        host += _BASE_SCALES[0] * mass + _BASE_SCALES[1] * damping
        blocks = 0.1 * peak * rng.standard_normal((5, extra_width, extra_width))
        assembler.add_blocks(host, 0, blocks)
        device = kernels.tangent_data(_WEIGHT, kernels.dynamic_data(*_BASE_SCALES))
        kernels.add_blocks(device, 0, blocks)
        worst['tangent'] = max(worst['tangent'], largest_difference(cp.asnumpy(device), host))
        worst['reduced tangent'] = max(worst['reduced tangent'], largest_difference(
            cp.asnumpy(kernels.reduced_values(device)), assembler.pattern.reduced(host).data))
        kernels.commit()
        shown_history, shown_cauchy = kernels.point_state()
        if set(shown_history) != set(trial):
            raise ValueError(f'{label} {model}: history {sorted(shown_history)}, expected {sorted(trial)}')
        differences = [largest_difference(shown_cauchy, cauchy)]
        differences += [largest_difference(shown_history[name], value) for name, value in trial.items()]
        worst['state'] = max(worst['state'], *differences)
        history = trial
    for name, value in worst.items():
        checks.add_bound(f'{label} {model} {name}', value,
                         _TANGENT_TOLERANCE if 'tangent' in name else _FORCE_TOLERANCE)


def _check_failures(checks, assembler):
    """A mirrored body (det F = -1) and a creep return that overflows raise FloatingPointError with the host's text, and
    leave no trial state to commit or factorise."""
    from . import constitutive
    from .finite_strain_kernels import FiniteStrainKernels
    points = np.asarray(assembler.dofs.dof_points(), dtype=np.float64)
    mirrored = np.zeros_like(points)
    mirrored[:, 1] = -2.0 * points[:, 1]
    stretched = np.zeros_like(points)
    stretched[:, 1] = 0.01 * points[:, 1]
    cases = {'neo_hookean': (mirrored, {}, constitutive.inverted_message),
             'mooney_rivlin': (mirrored, {}, constitutive.inverted_message),
             'garofalo_creep': (stretched, {'creep_reference_stress': 1e3}, constitutive.creep_message)}
    ones = np.ones(assembler.n_points)
    for model, (displacement, changed, message) in cases.items():
        youngs, _, constants = _MODELS[model]
        kernels = FiniteStrainKernels(assembler, model, constitutive.Parameters(
            youngs_modulus=youngs * ones, poisson_ratio=0.3 * ones, **{**constants, **changed}))
        kernels.force(np.zeros(assembler.n_vector), 1.0)
        name = f'{model} failure'
        checks.add_raises(name, lambda: kernels.force(displacement.reshape(-1), 1.0), FloatingPointError)
        checks.add(f'{name} text', checks[name].get('message') == message(model))
        checks.add_raises(f'{name}: no commit', kernels.commit, RuntimeError)
        checks.add_raises(f'{name}: no tangent', kernels.tangent_data, RuntimeError)


def _check_kernels(_):
    checks = SubChecks()
    rng = np.random.default_rng(17)
    assemblers = _assemblers()
    for label, assembler in assemblers.items():
        for model in _MODELS:
            _compare_model(checks, label, assembler, model, rng)
    _check_failures(checks, assemblers['3D P1'])
    _check_failures(checks, assemblers['2D P1 planar'])
    return checks.result(elements={label: int(sum(len(part.dofs) for part in assembler.kernel_parts()))
                                   for label, assembler in assemblers.items()})


# ---- nonlinear_solid_gpu: runs of the cpu cases on the gpu with the double cuDSS back end (the device route), by their
# own checks. The wave bar and the contact blocks are linear elastic there: here neo-Hookean at 5e-4 strain (its
# nonlinearity is far below the 3 % of the wave check) and J2 below yield (the elastic law exactly).
_ELASTIC_J2 = {'material_model': 'j2_plasticity', 'yield_stress': 1e15}


def _model_groups():
    """{group: ({run: ModelSpec}, check)}."""
    from . import selftests_nonlinear_solid as plane
    from . import selftests_nonlinear_solid3d as solid
    wave = {'generalized_alpha': solid._wave_specs()['generalized_alpha']}
    wave['generalized_alpha'].physics[0].settings['material_model'] = 'neo_hookean'
    patch = solid._patch_specs()
    for spec in patch.values():
        spec.physics[0].settings.update(_ELASTIC_J2)
    return {'2D J2': (plane._j2_specs(), plane._check_j2),
            '2D hyperelastic': (plane._hyper_specs(), plane._check_hyper),
            '2D creep': (plane._creep_specs(), plane._check_creep),
            '3D J2': (solid._j2_specs(), solid._check_j2),
            '3D hyperelastic': (solid._hyper_specs(), solid._check_hyper),
            '3D creep': (solid._creep_specs(), solid._check_creep),
            '3D wave': (wave, solid._check_wave),
            '3D contact': (patch, solid._check_patch)}


def _gpu_specs():
    if skip_without_cudss() is not None:
        return {}
    specs = {}
    for group, (runs, _) in _model_groups().items():
        for run, spec in runs.items():
            spec.solver_defaults.backend = 'gpu'
            specs[f'{group}: {run}'] = with_direct_node(spec, 'cudss')
    return specs


def _check_gpu(results_by_name):
    skipped = skip_without_cudss()
    if skipped is not None:
        return skipped
    checks = SubChecks()
    for group, (runs, check) in _model_groups().items():
        results = {run: results_by_name[f'{group}: {run}'] for run in runs}
        record = check(results)
        checks.add_error(group, record['error'], record['tolerance'])
        for run, result in results.items():
            solvers = (result.summary().get('solvers') or {}).get(_PHYSICS) or {}
            checks.add_bound(f'{group}: {run} tangents by the kernels',
                             (solvers.get('counters') or {}).get('kernel_tangents', 0), 1, at_least=True)
    return checks.result()


FINITE_STRAIN_KERNEL_CASES = (
    SelfTestCase(
        name='nonlinear_solid_kernels_gpu',
        label='Nonlinear solid: device element kernels vs the host evaluation (GPU)',
        description=('finite_strain_kernels.FiniteStrainKernels against constitutive.evaluate on the fem.finite_strain '
                     'assemblers: neo-Hookean, Mooney-Rivlin, J2, Norton and Garofalo creep on P1 / P2 tetrahedra (two '
                     'element chunks) and P1 / P2 triangles, plane strain and axisymmetric, random displacements over '
                     'two committed increments: force, history and Cauchy stress within '
                     f'{_FORCE_TOLERANCE:g}, tangent values with mass, damping and an extra block group (full and '
                     f'free-dof) within {_TANGENT_TOLERANCE:g} of the peak; an inverted body and an unconverged creep '
                     'return raise the host\'s error. measured = error = failed sub-checks, tolerance 0.'),
        specs=lambda: {}, check=_check_kernels, backends=('gpu',)),
    SelfTestCase(
        name='nonlinear_solid_gpu',
        label='Nonlinear solid: whole models on the device kernels and cuDSS (GPU)',
        description=('The J2 cycle and tension, hyperelastic stretch and creep cases of nonlinear_solid (axisymmetric) '
                     'and nonlinear_solid_3d, a neo-Hookean step-loaded bar with generalised-alpha and a block pressed '
                     'on a rigid plane (J2 below yield; penalty and augmented Lagrangian) on the gpu with the double '
                     'cuDSS back end, each by the check and tolerances of its cpu case, every run with tangents of the '
                     'device kernels (work counter kernel_tangents). Skipped without cuDSS. measured = error = failed '
                     'sub-checks, tolerance 0.'),
        specs=_gpu_specs, check=_check_gpu, backends=('gpu',)),
)
