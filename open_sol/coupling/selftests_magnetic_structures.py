"""Self-test of the magnetic forces on thin structures (definitions_magnetic_structures registers it):
currents_sheet_lorentz_force into a clamped plate, a flat shell, a quarter cylinder shell and a clamped film, and
magnetic_shell_maxwell_force into the flat shell, against closed forms; the total coupled loads and the support
reactions; the refusals of validation."""
import math

import numpy as np

from ..core.constants import TRIANGLE_MESH
from ..model.schema import FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, cpu_defaults, float32_value
from ..model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec,
                          ModelSpec, PhysicsSpec, StudySpec)

SHEET_LORENTZ = 'currents_sheet_lorentz_force'   # = definitions_magnetic_structures.SHEET_LORENTZ_NAME
SHELL_MAXWELL = 'magnetic_shell_maxwell_force'   # = definitions_magnetic_structures.SHELL_MAXWELL_NAME
_CURRENTS, _MAGNETIC, _STRUCTURE = 'currents', 'magnetics', 'structure'
_LORENTZ, _MAXWELL = 'lorentz', 'maxwell'
_FACES = ['x_lo', 'x_hi', 'y_lo', 'y_hi']
_AXES = 'xyz'
_MU0 = 4e-7 * math.pi

# ---- the film: a uniform current along x between a voltage on x_lo and 0 V on x_hi
_SIGMA = 1e6                 # S/m
_DENSITY = 1e6               # A/m^2, J_x
# ---- plate and shells: a = 1 m, aluminium, h = a / 100; K = 1 kA/m
_SIDE, _CELLS, _THICKNESS = 1.0, 16, 0.01
_YOUNGS, _POISSON = float32_value(70e9), float32_value(0.3)
_FILM_THICKNESS = 1e-3
_SHEET_CURRENT = _DENSITY * _FILM_THICKNESS
_B_Y, _B_Z = 1.0, 0.5        # T
_OUT_OF_PLANE_DENSITY = 1e5  # A/m^2, J_z of the lamination
_RADIUS, _CYLINDER_CELLS = 1.0, 6
# ---- film under tension: b = 0.2 mm, driven far below its first resonance
_FILM_SIDE, _FILM_CELLS = 0.2e-3, 16
_TENSION, _AREAL_DENSITY = 0.1, 3e-4   # N/m, kg/m^2
_METAL = 1e-7                # m
_FREQUENCY_FRACTION = 1e-3
_CLAMPED_PLATE = 0.00126532  # w_centre D / (q a^4), clamped square Kirchhoff plate
_CLAMPED_FILM = 0.0736713    # w_centre T / (p b^2), clamped square membrane

_FORCE_TOLERANCE = 1e-5      # float32 J and B of exactly resolved uniform / linear fields
_PLATE_TOLERANCE = 3e-2      # = the clamped plate self-test (MITC3 at a / 16)
_FILM_TOLERANCE = 1e-3       # P2 at b / 16
# of the Maxwell total: B of a face element is its centroid's, h / 3 off the wall: 2 h / (3 a) low; on the two y faces
# the centroids of unmirrored triangles differ by h / 3 in x, a net F_y of h / (3 a)
_STRESS_TOLERANCE = 1.0 / _CELLS


def _currents(length):
    return PhysicsSpec(_CURRENTS, 'electric_currents', features=[
        FeatureSpec('feed', 'voltage', ['x_lo'], {'voltage': _DENSITY * length / _SIGMA}),
        FeatureSpec('sink', 'voltage', ['x_hi'], {'voltage': 0.0})])


def _model(title, size, cell, properties, physics, couplings, study, derived=()):
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1]),
        geometry=[GeometrySpec('centre', 'point', {'x': 0.5 * size[0], 'y': 0.5 * size[1]})],
        materials=[MaterialSpec('metal', properties={'sigma_dc': _SIGMA, **properties}, selection=['all'])],
        physics=physics, couplings=couplings,
        derived_values=[DerivedValueSpec(name, f'{_STRUCTURE}_{name}', operation='expression') for name in derived],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=cell)],
        solver_defaults=cpu_defaults(), study=study)


def _lorentz(thickness, **params):
    return CouplingSpec(_LORENTZ, SHEET_LORENTZ, _CURRENTS, _STRUCTURE,
                        params={'conductor_thickness': thickness, **params})


def _solid_model(title, type_name, size, cell, settings, features, extra_physics, couplings, axes):
    """A plate or shell held on all four faces, stationary."""
    support = 'clamped' if type_name == 'plate' else 'fixed'
    structure = PhysicsSpec(_STRUCTURE, type_name, settings={'thickness': _THICKNESS, **settings},
                            features=[FeatureSpec('edges', support, list(_FACES)), *features])
    return _model(title, size, cell, {'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON},
                  [_currents(size[0]), *extra_physics, structure], couplings, StudySpec(type=STATIONARY_STUDY),
                  [f'coupled_force_{axis}' for axis in axes])


def _plate_spec():
    return _solid_model('Lorentz pressure on a clamped plate', 'plate', (_SIDE, _SIDE), _SIDE / _CELLS, {},
                        [FeatureSpec('w_centre', 'plate_probe', ['centre'], {'component': 'w'})], [],
                        [_lorentz(_FILM_THICKNESS, B_y=_B_Y)], 'z')


def _shell_spec():
    """The flat shell with both couplings: J_z between a flux wall (x_lo, A = 0) and mirrors (field normal) elsewhere,
    B_y = mu0 J_z (x - a), which also acts on the film current."""
    field = PhysicsSpec(_MAGNETIC, 'magnetostatics', settings={'discretization': 'quadratic'}, features=[
        FeatureSpec('wall', 'magnetic_insulation', ['x_lo']),
        FeatureSpec('mirror', 'symmetry', ['x_hi', 'y_lo', 'y_hi']),
        FeatureSpec('bars', 'current_source', ['all'], {'density': _OUT_OF_PLANE_DENSITY})])
    return _solid_model('Lorentz and Maxwell forces on a flat shell', 'shell', (_SIDE, _SIDE), _SIDE / _CELLS,
                        {'surface': 'flat'}, [], [field],
                        [_lorentz(_FILM_THICKNESS, B_y=_B_Y, B_z=_B_Z, magnetic_physics=_MAGNETIC),
                         CouplingSpec(_MAXWELL, SHELL_MAXWELL, _MAGNETIC, _STRUCTURE)], _AXES)


def _cylinder_spec():
    """A quarter cylinder with a hoop current in an axial field."""
    size = 0.5 * math.pi * _RADIUS
    return _solid_model('Lorentz pressure on a quarter cylinder', 'shell', (size, _SIDE), size / _CYLINDER_CELLS,
                        {'surface': 'cylinder', 'radius': _RADIUS}, [], [], [_lorentz(_FILM_THICKNESS, B_y=_B_Y)],
                        _AXES)


def _film_spec():
    first = math.sqrt(_TENSION / _AREAL_DENSITY) / (math.sqrt(2.0) * _FILM_SIDE)
    structure = PhysicsSpec(_STRUCTURE, 'membrane', features=[
        FeatureSpec('frame', 'clamped', list(_FACES)), FeatureSpec('w_centre', 'field_probe', ['centre'])])
    return _model('Lorentz-driven film', (_FILM_SIDE, _FILM_SIDE), _FILM_SIDE / _FILM_CELLS,
                  {'tension': _TENSION, 'areal_density': _AREAL_DENSITY}, [_currents(_FILM_SIDE), structure],
                  [_lorentz(_METAL, B_y=_B_Y)],
                  StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [_FREQUENCY_FRACTION * first]}))


def _specs():
    return {'plate': _plate_spec(), 'shell': _shell_spec(), 'cylinder': _cylinder_spec(), 'film': _film_spec()}


def _expected_forces():
    """{run: (F_x, F_y, F_z) [N]} of the coupled loads and {run: (tolerance [N] per component)}."""
    area = _SIDE ** 2
    scale = _SHEET_CURRENT * _B_Y * area
    wall = _MU0 * _OUT_OF_PLANE_DENSITY * _SIDE   # |B_y| on x_lo; the element means average to -wall / 2
    maxwell = _THICKNESS * _SIDE * wall ** 2 / (2.0 * _MU0)
    forces = {'plate': (0.0, 0.0, scale),
              'shell': (maxwell, -_SHEET_CURRENT * _B_Z * area, _SHEET_CURRENT * (_B_Y - 0.5 * wall) * area),
              'cylinder': (scale * _RADIUS / _SIDE, 0.0, scale * _RADIUS / _SIDE)}
    rounding = _FORCE_TOLERANCE * scale
    tolerances = {run: (rounding,) * 3 for run in forces}
    stress = rounding + _STRESS_TOLERANCE * maxwell
    tolerances['shell'] = (stress, stress, rounding)
    return forces, tolerances


def _refusals():
    """{name: (True when validation reports an error at the Lorentz coupling, whether it must)}."""
    from ..model.validate import validate

    def errors(spec):
        return any(issue.level == 'error' and tuple(issue.path) == ('coupling', _LORENTZ) for issue in validate(spec))

    outcomes = {}
    spec = _plate_spec()
    spec.couplings[0].params.pop('conductor_thickness')
    outcomes['no_thickness'] = (errors(spec), True)
    spec = _cylinder_spec()
    spec.physics[-1].settings['surface'] = 'sphere'
    outcomes['sphere'] = (errors(spec), True)
    for component, refused in (('B_x', True), ('B_y', False)):   # y_hi: the current runs along the mirror plane
        spec = _plate_spec()
        structure = spec.physics[-1]
        structure.features[0].selection = ['x_lo', 'x_hi', 'y_lo']
        structure.features.append(FeatureSpec('half', 'symmetry', ['y_hi']))
        spec.couplings[0].params = {'conductor_thickness': _FILM_THICKNESS, component: 1.0}
        outcomes[f'mirror_{component}'] = (errors(spec), refused)
    return outcomes


def _check(results_by_name):
    checks = SubChecks()
    forces, tolerances = _expected_forces()
    for run, expected in forces.items():
        results = results_by_name[run]
        derived = results.summary()['derived']
        reaction = results.result(_STRUCTURE, 'edges')
        for index, axis in enumerate(_AXES):
            if run == 'plate' and axis != 'z':
                continue
            total = float(derived[f'coupled_force_{axis}'])
            checks.add_error(f'{run}_F_{axis}', abs(total - expected[index]), tolerances[run][index], value=total,
                             expected=expected[index])
            # exact balance of the static solve: relative to the largest load of the run
            checks.add_error(f'{run}_reaction_{axis}', abs(float(reaction[f'F_{axis}']) + total)
                             / max(abs(value) for value in expected), _FORCE_TOLERANCE)
    stiffness = _YOUNGS * _THICKNESS ** 3 / (12.0 * (1.0 - _POISSON ** 2))
    deflection = _CLAMPED_PLATE * _SHEET_CURRENT * _B_Y * _SIDE ** 4 / stiffness
    values = results_by_name['plate'].result(_STRUCTURE, 'w_centre')['values']
    checks.add_relative('plate_w', np.asarray(values, dtype=np.float64)[-1], deflection, _PLATE_TOLERANCE)
    series = results_by_name['film'].result(_STRUCTURE, 'w_centre')['series']
    amplitude = _CLAMPED_FILM * _DENSITY * _METAL * _B_Y * _FILM_SIDE ** 2 / _TENSION
    checks.add_relative('film_w', np.asarray(series['w_re'], dtype=np.float64)[0], amplitude, _FILM_TOLERANCE)
    for name, (refused, wanted) in _refusals().items():
        checks.add(f'validation_{name}', refused == wanted, refused)
    return checks.result()


MAGNETIC_STRUCTURES_CASES = (
    SelfTestCase(
        name='magnetic_force_thin_structures', label='Magnetic forces on a plate, shells and a film',
        description=(f'{SHEET_LORENTZ}: a uniform film current K = {_SHEET_CURRENT:g} A/m along x in B_y = {_B_Y:g} T '
                     'gives the pressure K B_y: clamped plate against w = 0.00126532 p a^4 / D '
                     f'({_PLATE_TOLERANCE:g}), clamped film far below resonance against w = 0.0736713 p b^2 / T '
                     f'({_FILM_TOLERANCE:g}); flat shell with B_z = {_B_Z:g} T (F_y = -K B_z a^2) and the field B_y = '
                     f'mu0 J_z (x - a) of a magnetostatics beside it, whose {SHELL_MAXWELL} has the total h a B_wall^2 '
                     f'/ (2 mu0) along x ({_STRESS_TOLERANCE:g} of it, along x and y: the outer elements hold B one '
                     'third of a cell off the faces); quarter cylinder with a hoop current: the total '
                     'K L B R (1, 0, 1) of the line integral of I dl x B. Total coupled loads and minus the '
                     f'support reactions to {_FORCE_TOLERANCE:g} (float32 fields). Tolerances are estimates, not '
                     'calibrated. Validation: a film without thickness, a sphere, and a mirror plane along the '
                     'current with B in it are refused, with B normal to it accepted.'),
        specs=_specs, check=_check),
)
