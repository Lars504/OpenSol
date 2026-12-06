"""Self-test of the membrane beam_spot_coupling feature: a centred Gaussian spot on the fundamental drum mode of the
clamped silicon nitride rectangle against the closed-form spot overlap and effective mass (m / 4 for a small spot),
and the zero-point motion / g0 wiring of the membrane-in-the-middle pull; no physics imports."""
import math

from ...core.constants import C0, HBAR, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value
from ...model.spec import DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec

_PHYSICS = 'membrane'
_MEMBRANE_TYPE = 'membrane'    # = definition.MEMBRANE_TYPE_NAME (selftests never import the definition)
_FEATURE = 'spot'
_RECTANGLE = (1.0e-3, 0.7e-3)  # m, the template rectangle (selftests._RECTANGLE)
_CELL = _RECTANGLE[0] / 80.0   # m, P2 triangles
_TENSION = float32_value(50.0)              # N/m
_AREAL_DENSITY = float32_value(1.55e-4)     # kg/m^2
_WAIST = 1.0e-4                # m, 1/e^2 intensity radius (8 cells; tails at the frame ~ exp(-24))
_CAVITY_LENGTH = 0.01          # m
_WAVELENGTH = 1.064e-6         # m
_INDEX = 2.0
_THICKNESS = 50e-9             # m
_SPOT_TOLERANCE = 1e-3         # overlap / m_eff: the P2 mode (~1e-6), the peak dof off the centre by <= h / 4 (~1e-4)
_WIRING_TOLERANCE = 1e-12      # x_zpf and g0 from the table's own m_eff, Omega


def _spec():
    size_x, size_y = _RECTANGLE
    return ModelSpec(
        title='Self-test: beam-spot coupling of a clamped membrane rectangle',
        domain=DomainSpec(size_x=size_x, size_y=size_y),
        materials=[MaterialSpec('film', properties={'tension': _TENSION, 'areal_density': _AREAL_DENSITY},
                                selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _MEMBRANE_TYPE, features=[
            FeatureSpec('frame', 'clamped', ['x_lo', 'x_hi', 'y_lo', 'y_hi']),
            FeatureSpec(_FEATURE, 'beam_spot_coupling', params={
                'waist': _WAIST, 'cavity_length': _CAVITY_LENGTH, 'wavelength': _WAVELENGTH,
                'membrane_index': _INDEX, 'membrane_thickness': _THICKNESS})])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CELL)],
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}),
        solver_defaults=cpu_defaults())


def _reflectivity():
    """|r| of the lossless slab, written out independently of beam_spot.slab_reflectivity."""
    phase = 2.0 * math.pi * _INDEX * _THICKNESS / _WAVELENGTH
    numerator = (_INDEX ** 2 - 1.0) * math.sin(phase)
    denominator = complex((_INDEX ** 2 + 1.0) * math.sin(phase), 2.0 * _INDEX * math.cos(phase))
    return abs(numerator) / abs(denominator)


def _check(results_by_name):
    """Centred spot on u = sin(pi x / a) sin(pi y / b): O = exp(-(pi^2 w^2 / 8)(1 / a^2 + 1 / b^2)), m_eff = (rho_s a b
    / 4) / O^2; x_zpf = sqrt(hbar / (2 m_eff Omega)), g0 = 2 |r| omega_c / L x_zpf / (2 pi)."""
    size_x, size_y = _RECTANGLE
    table = results_by_name['rectangle'].result(_PHYSICS, _FEATURE)
    row = dict(zip(table['columns'], table['rows'][0]))
    overlap = math.exp(-(math.pi ** 2 * _WAIST ** 2 / 8.0) * (1.0 / size_x ** 2 + 1.0 / size_y ** 2))
    mass = _AREAL_DENSITY * size_x * size_y / 4.0 / overlap ** 2
    checks = SubChecks()
    checks.add_relative('spot_overlap', row['spot_overlap'], overlap, _SPOT_TOLERANCE)
    checks.add_relative('effective_mass', row['effective_mass'], mass, _SPOT_TOLERANCE,
                        small_spot_limit=_AREAL_DENSITY * size_x * size_y / 4.0)
    checks.add_relative('spot_fraction', table['spot_fraction'], 1.0, _SPOT_TOLERANCE)
    reflectivity = _reflectivity()
    checks.add_relative('reflectivity', row['reflectivity'], reflectivity, _WIRING_TOLERANCE)
    omega = 2.0 * math.pi * float(row['frequency'])
    zero_point = math.sqrt(HBAR / (2.0 * float(row['effective_mass']) * omega))
    checks.add_relative('zero_point_motion', row['zero_point_motion'], zero_point, _WIRING_TOLERANCE)
    pull = 2.0 * reflectivity * (2.0 * math.pi * C0 / _WAVELENGTH) / _CAVITY_LENGTH
    checks.add_relative('g0', row['g0'], pull * zero_point / (2.0 * math.pi), _WIRING_TOLERANCE)
    return checks.result()


MEMBRANE_BEAM_SPOT_CASES = (
    SelfTestCase(
        name='membrane_beam_spot_coupling',
        label='Membrane: beam-spot coupling of the fundamental drum mode',
        description=(f'beam_spot_coupling on the clamped {_RECTANGLE[0] * 1e3:g} x {_RECTANGLE[1] * 1e3:g} mm film '
                     f'(tension {_TENSION:g} N/m, areal density {_AREAL_DENSITY:.6g} kg/m^2, P2 triangles a / 80), a '
                     f'centred spot of waist {_WAIST * 1e6:g} um on the fundamental: spot_overlap = exp(-(pi^2 w^2 / '
                     '8)(1 / a^2 + 1 / b^2)) and effective_mass = (rho_s a b / 4) / O^2 (-> m / 4 for w -> 0) within '
                     f'{_SPOT_TOLERANCE:g} (the peak dof may sit up to h / 4 off the centre: ~1e-4), spot_fraction 1; '
                     f'reflectivity of the {_THICKNESS * 1e9:g} nm n = {_INDEX:g} slab at {_WAVELENGTH * 1e9:g} nm, '
                     'zero_point_motion = sqrt(hbar / (2 m_eff Omega)) and g0 = 2 |r| omega_c / L x_zpf / (2 pi) from '
                     f'the table values within {_WIRING_TOLERANCE:g}. measured = error = failed sub-checks.'),
        specs=lambda: {'rectangle': _spec()}, check=_check),
)
