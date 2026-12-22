"""Self-tests of the em_fdtd_3d inverse design (cpu): the adjoint gradient of mode-power objectives against central
differences on a short guide (extruded and free densities, a mirror plane), and a tiny optimization study with a minimum
width and gap whose J rises and whose design is exported."""
import numpy as np

from ...model.schema import OPTIMIZATION_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

_PHYSICS_NAME = 'em'
_PHYSICS_TYPE = 'em_fdtd_3d'          # literal (selftests never import the definition)

# A silicon-like strip along x in vacuum with a design block over it in the middle: ~6 cells per wavelength in the core.
# The gradient is that of the discrete model, so the coarse mesh does not matter.
_CELL = 50e-9                         # m
_PML_CELLS = 8
_LENGTH = 24 * _CELL                  # x window
_HALF_WIDTH = 10 * _CELL              # y window from the guide's symmetry plane to one side
_HEIGHT = 16 * _CELL                  # z window
_CORE_HALF_WIDTH, _CORE_Z = 3 * _CELL, (6 * _CELL, 10 * _CELL)
_DESIGN_X, _DESIGN_HALF_WIDTH = (9 * _CELL, 15 * _CELL), 4 * _CELL
_SOURCE_X, _INPUT_X, _OUTPUT_X = 3.5 * _CELL, 6 * _CELL, 19 * _CELL
_CORE_EPS = 12.0
_BAND = {'wavelength_start': 0.97e-6, 'wavelength_stop': 1.03e-6, 'n_wavelengths': 2}
_WAVELENGTH, _BANDWIDTH = 1.0e-6, 0.2  # pulse of ~500 steps, without a static remainder (exp(-(1 / 0.2)^2) at f = 0)
_MAX_DURATION = 2e-13                 # s (~2100 steps); the pulses should decay after ~700

_SEED = 5
_STEP = 0.01                          # central-difference step of the densities
_SHUTOFF = 1e-7                       # field energy left: ~3e-4 of the amplitude is cut off
# |difference - adjoint| relative to sum |gradient x direction|. Estimated, not calibrated: float32 fields leave ~1e-6
# in J against changes of ~1e-3, the cut-off ring-down ~3e-4 to 1e-3, the third derivative ~1e-3
_GRADIENT_TOLERANCE = 0.02


def _box(half, x_range, half_width, z_range):
    """Box around the symmetry plane y = 0 (half model) or the middle of the full one."""
    middle = 0.0 if half else _HALF_WIDTH
    return {'x0': x_range[0], 'x1': x_range[1], 'y0': 0.0 if half else middle - half_width,
            'y1': middle + half_width, 'z0': z_range[0], 'z1': z_range[1]}


def guide_design_spec(half, extrude_axis, objectives, design=None, study=None):
    """The strip with its design block; half: only y > 0 with a mirror on y_lo (E mirror-odd: E_y of the fundamental
    mode is even in y)."""
    settings = {'pml_cells': _PML_CELLS, **({'bc_y_lo': 'antisymmetric'} if half else {})}
    monitors = [FeatureSpec(name, 'mode_monitor', [], {'normal': 'x', 'position': position, 'mode_number': 1, **_BAND})
                for name, position in (('input', _INPUT_X), ('output', _OUTPUT_X))]
    return ModelSpec(
        title='Self-test: 3D FDTD inverse design of a strip section',
        domain=DomainSpec(size_x=_LENGTH, size_y=_HALF_WIDTH * (1 if half else 2), size_z=_HEIGHT),
        geometry=[GeometrySpec('core', 'box', _box(half, (0.0, _LENGTH), _CORE_HALF_WIDTH, _CORE_Z)),
                  GeometrySpec('block', 'box', _box(half, _DESIGN_X, _DESIGN_HALF_WIDTH, _CORE_Z))],
        materials=[MaterialSpec('core_material', properties={'eps_r': _CORE_EPS}, selection=['core'])],
        physics=[PhysicsSpec(_PHYSICS_NAME, _PHYSICS_TYPE, settings=settings, features=[
            FeatureSpec('launch', 'mode_source', [], {'normal': 'x', 'position': _SOURCE_X, 'mode_number': 1,
                                                      'wavelength': _WAVELENGTH, 'bandwidth': _BANDWIDTH}),
            *monitors,
            FeatureSpec('design', 'design_region', ['block'],
                        {'eps_min': 1.0, 'eps_max': _CORE_EPS, 'extrude_axis': extrude_axis, **(design or {})}),
            *(FeatureSpec(name, 'adjoint_objective', [], params) for name, params in objectives.items())])],
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        study=StudySpec(type=OPTIMIZATION_STUDY, settings={'auto_shutoff': _SHUTOFF, 'max_duration': _MAX_DURATION,
                                                           **(study or {})}),
        solver_defaults=SolverDefaultsSpec(backend='cpu'))


# ---- gradient ----
# two adjoint runs: the output (maximised, and pulled to a target at a wavelength of its own) and the reflection
_GRADIENT_OBJECTIVES = {
    'through': {'port': 'output', 'direction': 'positive'},
    'tap': {'port': 'output', 'direction': 'positive', 'target': 0.4, 'weight': 2.0, 'wavelengths': [1.01e-6]},
    'reflected': {'port': 'input', 'direction': 'negative', 'weight': -0.5}}


def _gradient_deviations(spec, coherent):
    """(deviations of the adjoint directional derivatives (_GRADIENT_TOLERANCE's measure), details) along a direction
    of random signs and, if coherent, one along the signs of the gradient."""
    from ...model.builder import build
    session = build(spec, log=lambda level, message: None)
    try:
        solver = session.sim.physics[_PHYSICS_NAME]
        solver.configure_design_pulses(_SHUTOFF, _MAX_DURATION)
        region = solver.design_regions[0]
        rng = np.random.default_rng(_SEED)

        def solve(density):
            region.set_density(density)
            solver.materials_changed(region.array_names)
            return solver.solve_design()

        density = rng.uniform(0.3, 0.7, region.n_variables)
        sensitivity = solve(density)
        eps_gradient = sum(region.gather(values) for values in sensitivity.cell_gradients.values())
        gradient = region.density_gradient(eps_gradient)
        directions = [rng.uniform(0.2, 1.0, density.size) * rng.choice([-1.0, 1.0], density.size)]
        if coherent:
            directions.append(rng.uniform(0.2, 1.0, density.size) * np.sign(gradient))
        deviations, ratios = [], []
        for direction in directions:
            difference = (solve(density + _STEP * direction).objective
                          - solve(density - _STEP * direction).objective) / (2.0 * _STEP)
            adjoint = float(gradient @ direction)
            deviations.append(abs(difference - adjoint) / float(np.sum(np.abs(gradient * direction))))
            ratios.append(adjoint / difference)
        return deviations, {'objective': sensitivity.objective, 'ratios': ratios, 'variables': region.n_variables,
                            'pulses': [dict(record) for record in solver.design.records]}
    finally:
        session.close()


def _refusal_checks(checks) -> None:
    """The gradient model validates; a design on a port plane and a run without an objective are errors."""
    from ...model.validate import validate
    spec = guide_design_spec(False, 'z', _GRADIENT_OBJECTIVES)

    def errors(changed):
        return [issue.message for issue in validate(changed) if issue.level == 'error']

    checks.add('model_valid', not errors(spec), errors(spec))
    spec.geometry[1].params['x1'] = _OUTPUT_X + _CELL
    messages = errors(spec)
    checks.add('design_on_port_refused', any("mode_monitor 'output'" in text for text in messages), messages)
    messages = errors(guide_design_spec(False, 'z', {}))
    checks.add('missing_objective_refused', any('adjoint_objective' in text for text in messages), messages)


def _check_gradient(_results):
    checks, details = SubChecks(), {}
    _refusal_checks(checks)
    for label, half, extrude_axis, coherent in (('extruded', False, 'z', True), ('free_mirrored', True, 'none', False)):
        spec = guide_design_spec(half, extrude_axis, _GRADIENT_OBJECTIVES, {'filter_radius': 1.5 * _CELL})
        deviations, details[label] = _gradient_deviations(spec, coherent)
        for name, deviation in zip(('random_signs', 'gradient_signs'), deviations):
            checks.add_error(f'{label}_{name}', deviation, _GRADIENT_TOLERANCE)
        checks.add(f'{label}_decayed', all(record['stop_reason'] == 'decayed' for record in details[label]['pulses']))
        checks.add(f'{label}_runs', len(details[label]['pulses']) == 3, len(details[label]['pulses']))
    return checks.result(**details)


# ---- optimization study ----
_LENGTH_LIMIT = 2 * _CELL
_RISE = 0.01                          # J (sum of two power fractions) gained by the unconstrained iterations, at least


def _optimization_specs():
    return {'run': guide_design_spec(
        True, 'z', {'through': {'port': 'output', 'direction': 'positive'}},
        {'filter_radius': 2 * _CELL, 'projection_beta': 8.0},
        {'max_iterations': 3, 'tolerance': 1e-3, 'auto_shutoff': 1e-5, 'length_scale_iterations': 2,
         'minimum_width': _LENGTH_LIMIT, 'minimum_gap': _LENGTH_LIMIT})}


def _check_optimization(results_by_name):
    from ...model.fab_layout import plane_layout
    results = results_by_name['run']
    checks = SubChecks()
    design = results.result(_PHYSICS_NAME, 'design')
    history = np.asarray(design['series']['objective'], dtype=np.float64)
    checks.add('iterations', history.size >= 2, history.tolist())
    checks.add('objective_rises', history.size >= 2 and float(np.max(history[1:]) - history[0]) > _RISE,
               history.tolist())
    record = results.summary()['optimization']
    checks.add('length_check', all(key in record.get('length_scale', {}) for key in ('minimum_width', 'minimum_gap',
                                                                                     'passed')))
    through = results.result(_PHYSICS_NAME, 'through')
    fractions = np.asarray(through['series']['value'], dtype=np.float64)
    checks.add('fractions', fractions.shape == (2,) and bool(np.all((fractions >= 0.0) & (fractions <= 1.02))),
               fractions.tolist())
    checks.add_error('objective_is_the_sum', abs(float(np.sum(through['series']['weighted']))
                                                 - record['objective_final']), 1e-9)
    layout = plane_layout(_optimization_specs()['run'], {}, z=0.5 * sum(_CORE_Z),   # as export_layout(design=...)
                          designs=[(_PHYSICS_NAME, 'design', design['layout'])])
    names = [layer.name for layer in layout.layers]
    checks.add('mask_layer', f'{_PHYSICS_NAME}.design' in names, names)
    return checks.result(history=history.tolist(), fractions=fractions.tolist(), summary=record)


FDTD_DESIGN_3D_CASES = (
    SelfTestCase(
        'em3d_fdtd_design_gradient', 'em_fdtd_3d adjoint gradient against differences',
        'dJ/d density of the pulse adjoint (two mode-power objectives at an output port, one with a target at a '
        'wavelength of its own, and a reflection) against central differences of J on a strip with a design block: '
        'one density per column on the full model, one per cell on the half model behind a mirror plane. The adjoint '
        'is the gradient of the discrete model, so only the cut-off ring-down, single precision and the difference '
        'step separate the two (tolerance estimated, not calibrated). A design on a port plane and a missing objective '
        'are refused. 24 pulses of ~1400 steps on 24 000 to '
        '47 000 cells.',
        specs=dict, check=_check_gradient, backends=('cpu',)),
    SelfTestCase(
        'em3d_fdtd_design_optimization', 'em_fdtd_3d optimization study of a strip section',
        'Three L-BFGS-B iterations and two constrained ones on a z-extruded design block raise the transmitted mode '
        'power summed over two wavelengths; the finished design is measured, the per-wavelength transmissions add up '
        'to J and the design becomes a mask layer. about 20 pulses on 24 000 cells.',
        specs=_optimization_specs, check=_check_optimization),
)
