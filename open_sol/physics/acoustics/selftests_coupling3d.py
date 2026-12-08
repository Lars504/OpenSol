"""Self-tests of the structure_coupling on tetrahedra (pressure_acoustics / pressure_acoustics_transient with a
solid_mechanics_3d layer): the 1D fluid-loaded layers of selftests_coupling (a piston-driven layer radiating into water,
frequency_response) and selftests_coupling_transient (a Gaussian pulse reflected by a layer fixed at its back,
time_dependent), one element wide in y and z with rollers on the solid's sides, against the same 1D closed forms; no
physics imports."""
import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import max_relative_error, normalized_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from . import selftests_coupling as harmonic
from . import selftests_coupling_transient as transient
from .selftests_harmonic import PHYSICS as HARMONIC_PHYSICS
from .selftests_harmonic import TYPE_NAME as HARMONIC_TYPE
from .selftests_harmonic import _graded, _probe_values
from .selftests_transient import PHYSICS as TRANSIENT_PHYSICS
from .selftests_transient import TYPE_NAME as TRANSIENT_TYPE
from .selftests_transient import _series

_SOLID = 'solid'
_SOLID_TYPE = 'solid_mechanics_3d'   # = mechanics.definition3d.SOLID_3D_TYPE_NAME
_SIDES = ['y_lo', 'y_hi', 'z_lo', 'z_hi']   # rollers: the laterally held layer of the 1D closed forms


def _points(layer, offsets, element, kind):
    """(point geometry, probe features of `kind`) on the duct axis at the offsets past the interface."""
    middle = 0.5 * element
    geometry, features = [], []
    for index, offset in enumerate(offsets):
        geometry.append(GeometrySpec(f'p{index}', 'point', {'x': layer + offset, 'y': middle, 'z': middle}))
        features.append(FeatureSpec(f'probe{index}', kind, [f'p{index}']))
    return geometry, features


def _layer_spec(title, physics, physics_type, settings, layer, fluid, element, acoustics, probe_geometry, solid,
                study_type, study_settings, stored):
    """Plate box [0, layer] x [0, h]^2 (polymer), water box beyond it to layer + fluid, one builtin tetrahedron mesh of
    cell h = element (one cell across: the field is 1D); the acoustics and a quadratic solid_mechanics_3d."""
    total = layer + fluid
    plate = GeometrySpec('plate', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': layer, 'y1': element,
                                          'z1': element})
    water = GeometrySpec('water', 'box', {'x0': layer, 'y0': 0.0, 'z0': 0.0, 'x1': total, 'y1': element,
                                          'z1': element})
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=total, size_y=element, size_z=element),
        geometry=[plate, water] + list(probe_geometry),
        materials=[MaterialSpec('polymer', properties={'youngs_modulus': harmonic._YOUNGS_MODULUS,
                                                       'poisson_ratio': harmonic._POISSON_RATIO,
                                                       'rho': harmonic._SOLID_DENSITY}, selection=['plate']),
                   MaterialSpec('water', properties={'rho': harmonic._FLUID_DENSITY,
                                                     'sound_speed': harmonic._FLUID_SPEED}, selection=['water'])],
        physics=[PhysicsSpec(physics, physics_type, settings=dict(settings), features=list(acoustics)),
                 PhysicsSpec(_SOLID, _SOLID_TYPE, settings={'discretization': 'quadratic'}, features=list(solid))],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=element, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=study_type, settings=dict(study_settings), stored_fields=list(stored)))


# ---- pressure_acoustics_structure_coupling_3d: selftests_coupling's piston-driven layer (planar run) ----
def _harmonic_spec():
    geometry, probes = _points(harmonic._LAYER, harmonic._PROBE_OFFSETS, harmonic._ELEMENT, 'frequency_probe')
    acoustics = [FeatureSpec('coupling', 'structure_coupling', ['plate'], {'solid_physics': _SOLID}),
                 FeatureSpec('absorbing', 'impedance', ['x_hi'])] + probes
    solid = [FeatureSpec('piston', 'displacement', ['x_lo'], {'u_x': harmonic._U0}),
             FeatureSpec('sides', 'roller', list(_SIDES))]
    return _layer_spec('Self-test: piston-driven fluid-loaded layer on tetrahedra', HARMONIC_PHYSICS, HARMONIC_TYPE,
                       {'discretization': 'quadratic'}, harmonic._LAYER, harmonic._FLUID, harmonic._ELEMENT, acoustics,
                       geometry, solid, FREQUENCY_RESPONSE_STUDY, {'frequencies': list(harmonic._FREQUENCIES)},
                       [f'{HARMONIC_PHYSICS}.p_abs', f'{_SOLID}.u_abs'])


def _check_harmonic(results_by_name):
    results = results_by_name['tetrahedra']
    errors, tolerances, details = {}, {}, {}
    for index, frequency in enumerate(harmonic._FREQUENCIES):
        expected = harmonic._expected(frequency, harmonic._PROBE_OFFSETS)
        measured = _probe_values(results, len(harmonic._PROBE_OFFSETS), frequency_index=index)
        item = f'{frequency:g} Hz'
        errors[item] = max_relative_error(measured, expected)
        tolerances[item] = harmonic._TOLERANCE
        details[item] = {'measured_abs': np.abs(measured).tolist(), 'expected_abs': np.abs(expected).tolist()}
    return _graded(errors, tolerances, details)


# ---- pressure_acoustics_transient_structure_coupling_3d: selftests_coupling_transient's reflected pulse ----
def _transient_spec():
    geometry, probes = _points(transient._LAYER, transient._PROBE_OFFSETS, transient._ELEMENT, 'pressure_probe')
    centre = transient._LAYER + transient._PULSE_OFFSET
    acoustics = [FeatureSpec('coupling', 'structure_coupling', ['plate'], {'solid_physics': _SOLID}),
                 FeatureSpec('pulse', 'initial_pressure', ['water'], {
                     'pressure': f'exp(-((x - {centre!r}) / {transient._PULSE_SIGMA!r})**2)'}),
                 FeatureSpec('absorbing', 'impedance', ['x_hi'])] + probes
    solid = [FeatureSpec('back', 'fixed', ['x_lo']), FeatureSpec('sides', 'roller', list(_SIDES))]
    return _layer_spec('Self-test: pulse reflected by a fluid-loaded layer on tetrahedra', TRANSIENT_PHYSICS,
                       TRANSIENT_TYPE, {'discretization': 'quadratic', 'scheme': 'newmark',
                                        'time_step': transient._STEP},
                       transient._LAYER, transient._FLUID, transient._ELEMENT, acoustics, geometry, solid,
                       TIME_DEPENDENT_STUDY, {'duration': transient._DURATION}, [f'{TRANSIENT_PHYSICS}.p'])


def _check_transient(results_by_name):
    results = results_by_name['tetrahedra']
    reference = transient._reflected_signal()
    errors, tolerances, details = {}, {}, {}
    for index, offset in enumerate(transient._PROBE_OFFSETS):
        times, measured = _series(results, index)
        expected = transient._expected(offset, times, reference)
        item = f'{offset:g} m'
        errors[item] = (float(np.max(np.abs(measured - expected))) / 0.5
                        if times.size > 1 and measured.shape == expected.shape else float('nan'))
        tolerances[item] = transient._TOLERANCE
        details[item] = {'samples': int(times.size),
                         'peak_measured': float(np.max(np.abs(measured))) if measured.size else None,
                         'peak_expected': float(np.max(np.abs(expected))) if expected.size else None}
    return normalized_result({item: errors[item] / tolerances[item] for item in errors}, details, errors=errors,
                             tolerances=tolerances)


_HARMONIC_DESCRIPTION = (
    'The planar run of pressure_acoustics_structure_coupling on builtin tetrahedra: frequency_response at '
    f'{", ".join(f"{f:g}" for f in harmonic._FREQUENCIES)} Hz of a solid_mechanics_3d polymer layer '
    f'({harmonic._LAYER:g} m along x, rollers on y_lo / y_hi / z_lo / z_hi) driven by u_x = {harmonic._U0:g} m on x_lo '
    f'and coupled to pressure_acoustics water ({harmonic._FLUID:g} m, rho c impedance on x_hi), one P2 cell of '
    f'{harmonic._ELEMENT:g} m across, against the 1D closed form with the radiation traction fed back (constrained '
    f"modulus M = E (1 - nu) / ((1 + nu) (1 - 2 nu))) at {', '.join(f'{d:g}' for d in harmonic._PROBE_OFFSETS)} m "
    f'past the interface within {harmonic._TOLERANCE:g} of max |p|. measured = error = the worst item in tolerance '
    'units, tolerance 1.')
_TRANSIENT_DESCRIPTION = (
    'The planar run of pressure_acoustics_transient_structure_coupling on builtin tetrahedra: time_dependent '
    f'pressure_acoustics_transient water ({transient._FLUID:g} m, rho c impedance on x_hi) coupled to a '
    f'solid_mechanics_3d polymer layer ({transient._LAYER:g} m, fixed on x_lo, rollers on its sides), one P2 cell of '
    f'{transient._ELEMENT:g} m across, Newmark dt {transient._STEP:g} s over {transient._DURATION:g} s; an initial '
    f'Gaussian (sigma {transient._PULSE_SIGMA:g} m) {transient._PULSE_OFFSET:g} m past the interface at rest against '
    "both d'Alembert halves plus the reflected wave irfft(R rfft(p_inc)) of the fluid-loaded layer, at "
    f"{', '.join(f'{d:g}' for d in transient._PROBE_OFFSETS)} m past the interface: max |p - p_exact| within "
    f'{transient._TOLERANCE:g} of the incident half\'s peak 0.5. measured = error = the worst item in tolerance units, '
    'tolerance 1.')

COUPLING_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='pressure_acoustics_structure_coupling_3d',
        label='Pressure acoustics on tetrahedra: piston-driven fluid-loaded elastic layer (two-way coupling)',
        description=_HARMONIC_DESCRIPTION, specs=lambda: {'tetrahedra': _harmonic_spec()}, check=_check_harmonic),
)

COUPLING_TRANSIENT_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='pressure_acoustics_transient_structure_coupling_3d',
        label='Pressure acoustics transient on tetrahedra: pulse reflected by a fluid-loaded elastic layer',
        description=_TRANSIENT_DESCRIPTION, specs=lambda: {'tetrahedra': _transient_spec()}, check=_check_transient,
        heavy=True),   # 1400 coupled Newmark steps with per-step solid publishing (estimated >= 3 s; not timed)
)
