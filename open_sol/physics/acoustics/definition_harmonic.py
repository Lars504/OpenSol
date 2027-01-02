"""Model-layer definition of the 'pressure_acoustics' physics type (frequency-domain pressure acoustics on triangle and
tetrahedron meshes: settings, PML, features, the elastic_waves rho / sound_speed Params, validation, estimates) plus its
selftest loader; registered by physics/acoustics/definition.register."""
import cmath
import math

import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import (FACES, FACES_3D, FACE_LABELS, FREE_MESH_KINDS, TETRAHEDRON_MESH,
                               TRIANGLE_MESH)
from ...core.harmonic_probe import harmonic_probe_result
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     FLOAT64_CSR_ENTRY_BYTES, INT32_BYTES, MemoryEstimate, host_counted_lu_bytes,
                                     solver_item, superlu_host_bytes)
from ...core.mirror import feature_mirror_faces, mirror_faces
from ...core.model_check import reported_elsewhere
from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...fem.diffusion import FEM_FILL_FACTOR, lagrange_entries_per_dof
from ...fem.diffusion3d import FEM_FILL_FACTOR_3D
from ...fem.pml import DEFAULT_PML_REFLECTION
from ...model.definition_helpers import (AXISYMMETRIC, AXISYMMETRIC_SPACE_SETTINGS, DIFFUSION_DIRECT_BACK_ENDS,
                                         DISCRETIZATION_PARAM, KEPT_SOLUTION_BYTES_PER_DOF, axisymmetric_issues,
                                         cudss_external, dof_map_bytes, element_order, element_term_ops,
                                         face_conflicts, frequency_response_values, frequency_sweep_counts,
                                         geometry_param,
                                         harmonic_frequency_items, host_direct_back_end, is_axisymmetric,
                                         linear_host_direct_at,
                                         mirror_face_issues, mirror_feature_issues, numpy_calls,
                                         own_mirror_face_conflicts, plain_number, reduced_sweep_memory_items,
                                         reduced_sweep_time_items,
                                         reports_model_checks, resolved_back_end, scalar_harmonic_build_items,
                                         scalar_harmonic_build_items_3d, selected_material_data,
                                         shell_element_fraction, study_frequencies, study_frequency_band,
                                         validate_points_inside, held_face_issues)
from ...model.expressions import Expression, ExpressionError
from ...model.geometry import expand_entities, point_z
from ...model.schema import (FREQUENCY_RESPONSE_STUDY, DomainRequirements, FeatureType, Issue, Param, PhysicsType,
                             SolverRole, feature_path, refusal_issue)
from ...solvers.host_direct import factor_label, host_direct_precision, solver_host_bytes, superlu_bytes_scale
from ...solvers.direct_estimates import (CUDSS_SOLVE_PHASE, device_pencil_bytes, mesh_factor_entries,
                                         mesh_superlu_bytes, operator_copy_bytes, solve_buffer_bytes,
                                         solve_peak_bytes)
from ...solvers.solve_steps import frequency_sweep_steps
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, scipy_available
from ..mechanics.pml3d import DEFAULT_PML_CELLS, PMLPadding
from .definition import ELASTIC_WAVES
from .definition_coupling import STRUCTURE_COUPLING_FEATURES, coupled, coupled_size, validate_impedance
from .definition_ports import (PERIODIC_PARAMS, SOUND_PORT_FEATURES, joined, joined_expansions, joined_size,
                               joined_sweep_items, periodic_axes, port_and_cell_issues, solver_periodic_arguments)
from .solver_harmonic_fem import (ACOUSTIC_HARMONIC_SCHEMA, BACKGROUND_KINDS, FIELD_INFOS, SIDES, STATE_NAMES,
                                  BackgroundPressure)

TYPE_NAME = 'pressure_acoustics'       # = selftests_harmonic.TYPE_NAME (selftests never import this)
INSTANCE_NAME = 'pressure_acoustics'
_WALL_LAYER = 'thermoviscous_boundary_layer'   # adds to the condition of its face; of the others the last one acts
_BOUNDARY_FEATURES = ('sound_hard', 'sound_soft', 'prescribed_pressure', 'impedance', 'vibrating_boundary', _WALL_LAYER)
# of two conditions on one outer face only the last one acts; on an object's outline the held pressure, else they add up
HELD_PRESSURES = ('sound_soft', 'prescribed_pressure')
BOTH_ON_A_FACE = {   # definition_helpers.face_conflicts
    frozenset({'impedance', 'vibrating_boundary'}): 'draw the wall as a rigid_obstacle at the face and select its '
                                                    'object in both: on an outline they add up (a wall moving behind the '
                                                    'absorber)',
    frozenset({'impedance'}): 'one impedance 1 / (1 / Z1 + 1 / Z2)',
    frozenset({'vibrating_boundary'}): 'one vibrating_boundary with the sum of the motions',
}
# core.mirror.MIRROR_FEATURES['pressure_acoustics'] (symmetry +1, antisymmetry -1): their outer faces are model mirror
# planes; symmetry = the sound-hard face (p even), antisymmetry = sound soft (p odd)
_SYMMETRY, _ANTISYMMETRY = 'symmetry', 'antisymmetry'
_MIRROR_FEATURE_TYPES = (_SYMMETRY, _ANTISYMMETRY)
_PLANE_RTOL = 1e-9   # a point / rigid plane on a mirror plane: within this x the longest domain side
# a boundary feature on another physics' mirror plane (definition_helpers.mirror_face_issues)
_MIRROR_FACE_CONSEQUENCE = (
    'the even mirror image of the pressure there is the default sound-hard face (p unfolds even); sound_soft is the '
    'odd mirror (give this physics an antisymmetry face for that), prescribed_pressure, impedance and '
    'vibrating_boundary have no mirror image. Remove the feature for the mirror image of the drawn half')
_MIN_ELEMENTS_PER_WAVELENGTH = {1: 10.0, 2: 5.0}   # resolution warning (P1 / P2, the industry rule of thumb)
_DIRECTIONS = ('+x', '-x', '+y', '-y', '+z', '-z', 'custom')
_MOTION_POWERS = {'acceleration': 0, 'velocity': 1, 'displacement': 2}   # (j omega)^power x amplitude = acceleration
# 'linear' role: sparse_direct, the cuDSS back ends (gpu backend: fem.harmonic keeps the reduced K, C, M on the device
# and refactorises the LDL^T per frequency on one plan, factorize_pencil); back_end 'auto' = cudss_mixed on the gpu
# backend with nvmath-python (basiri2019 E2, 76,740 unknowns: 15 ms per frequency vs 3.2 s SuperLU), PARDISO on
# large cpu models with pydiso, else host SuperLU; the MUMPS / PARDISO back ends of DIFFUSION_DIRECT_BACK_ENDS
# factorise the host terms of a HostPencil
# (LDL^T, analysis reused per frequency through previous=, factorize_pencil); cusolver_qr refused (factorize_host would
# silently run SuperLU)
PRESSURE_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                  setting_choices={'back_end': DIFFUSION_DIRECT_BACK_ENDS},
                                  auto_back_ends={TRIANGLE_MESH: 'cudss_mixed', TETRAHEDRON_MESH: 'cudss_mixed'})
# one Param object per shared material property name: the elastic_waves rho / sound_speed (registered first)
_ELASTIC_PROPERTIES = {param.name: param for param in ELASTIC_WAVES.material_properties}
_MATERIAL_PROPERTIES = (_ELASTIC_PROPERTIES['rho'], _ELASTIC_PROPERTIES['sound_speed'])
# uncalibrated estimate constants: host complex CSR copies (K, C, M data, the union and reduced operators), complex
# full-numbering vectors (values, loads, background, total, scattered, extra) per dof, local dofs per element
_HOST_CSR_COPIES = 5
_JOINED_CSR_COPIES = 5   # joined_solve.JoinedPencil: K, M, C on the joined rows, the values of a frequency, bordered
_HOST_VECTORS_PER_DOF = 10
_LOCAL_DOFS = {(2, 1): 3, (2, 2): 6, (3, 1): 4, (3, 2): 10}

# ---- settings ----
_GEOMETRY_PARAM = geometry_param(
    'a fluid uniform along z; point sources are line sources, surface results per metre of depth',
    'azimuthal order 0; surface means are area-weighted, weighted integrals cover the whole ring; no PML on x_lo. 2D '
    'models only (validation errors on axisymmetric in 3D)',
    'point sources are line sources along the depth.',
    'A point source on the axis is a point source, elsewhere a ring around the axis.',
    axis_text='a boundary condition there does nothing; validation warns')


def _pml_params():
    """pml_<face> per outer face, pml_cells, pml_reflection and pml_frequency."""
    faces = tuple(Param(
        f'pml_{face}', 'bool', False, label=f'Absorbing layer beyond the {FACE_LABELS[face].lower()}',
        help=('Perfectly matched layer beyond this face: the mesh grows pml_cells x the mesh dx (h_max) there '
              '(triangles: pml_layers structured element layers; tetrahedra: a shell), material continued from the '
              'window edge, fixed complex stretch s = 1 - j beta (d / w)^2 (d the depth, w the thickness), beta from '
              'pml_reflection for the fastest sound speed in the layer at pml_frequency; outer side held at p = 0. '
              'Higher frequencies and slower waves are absorbed more. No boundary feature may select the face (the '
              "layer's inner side); z faces in 3D only; not on x_lo with geometry axisymmetric. Another physics on "
              'the same mesh must not request layers on other faces (the run fails).'),
        tip=(f'Lets sound leave through the {FACE_LABELS[face].lower()} as if the fluid continued forever.\n\nAdds an '
             'absorbing layer outside the drawn region; no boundary condition can be placed on this edge then.'))
        for face in FACES_3D)
    cells = Param('pml_cells', 'int', DEFAULT_PML_CELLS, label='Absorbing layer thickness', unit='1', min=1, max=100,
                  help='In element sizes (x the mesh dx, h_max); about half a wavelength or more at the lowest '
                       'frequency, 6-12 typical. Triangles: MeshSpec pml_layers sets the element layers across it.',
                  tip='Thickness of the absorbing layers, in element sizes.\n\nAbout half a wavelength or more at the '
                      'lowest frequency; 8 is typical.')
    reflection = Param('pml_reflection', 'float', DEFAULT_PML_REFLECTION, label='Absorbing layer reflection', unit='1',
                       min=0.0, min_exclusive=True, max=0.5,
                       help='Theoretical round-trip normal-incidence reflection R at pml_frequency for the fastest '
                            'sound speed c of the layer: beta = 3 ln(1 / R) c / (2 omega w). A very small R makes the '
                            'profile steep, which the elements reflect instead: 1e-3 to 1e-8 typical.',
                       tip='Share of a wave that survives crossing the absorbing layer and back.\n\n1e-6 is typical; '
                           'much smaller values make the layer itself reflect.')
    frequency = Param('pml_frequency', 'float', None, label='Absorbing layer frequency', unit='Hz', min=0.0,
                      min_exclusive=True, optional=True,
                      help='Where pml_reflection holds (the stretch is frequency-independent: K and M are assembled '
                           'once); empty = the lowest study frequency (absorption only grows above it).',
                      tip='Frequency at which the absorbing layers are tuned.\n\nLeave empty to use the lowest '
                          'frequency of the study.')
    return faces + (cells, reflection, frequency)


_SETTINGS = (_GEOMETRY_PARAM, DISCRETIZATION_PARAM, *_pml_params(), *PERIODIC_PARAMS)

# ---- feature params ----
_PHASE_TIP = 'Phase shift of this drive in degrees.'


def _phase_param(what):
    return Param('phase', 'float', 0.0, label='Phase', unit='deg',
                 help=f'Phase of {what} (phasors exp(+j omega t)).', tip=_PHASE_TIP)


_BACKGROUND_WAVE_VISIBLE = (('wave', ('plane_wave', 'standing_wave')),)
_BACKGROUND_PARAMS = (
    Param('wave', 'choice', 'plane_wave', label='Background wave', choices=BACKGROUND_KINDS,
          choice_labels=(('plane_wave', 'Plane wave'), ('standing_wave', 'Plane wave on a rigid plane'),
                         ('expression', 'Expression')),
          help='plane_wave: p_b = p0 exp(-j k d . x) along the unit direction d, k = 2 pi f / background_sound_speed; '
               'standing_wave: that wave reflected by a rigid plane normal to an axis direction, p_b = 2 p0 cos(k (u '
               '- plane_position)), u the coordinate along that axis (a floor: direction -y, plane_position 0 gives 2 '
               'p0 cos(k y)); expression: p_b = pressure_re + j pressure_im, the same at every frequency (sweep a '
               'parameter for a frequency-dependent one; its gradient on outer faces by central differences).',
          tip='The sound wave arriving at the structure.\n\n- Plane wave: a wave travelling in one direction.\n- Plane '
              'wave on a rigid plane: the wave plus its reflection from a hard floor or wall.\n- Expression: any '
              'pressure field you enter.'),
    Param('amplitude', 'float', 1.0, label='Amplitude', unit='Pa', visible_if=_BACKGROUND_WAVE_VISIBLE,
          help='Peak pressure p0 of the incident wave (a standing wave peaks at 2 p0).',
          tip='Peak pressure of the arriving wave.'),
    Param('phase', 'float', 0.0, label='Phase', unit='deg', visible_if=_BACKGROUND_WAVE_VISIBLE,
          help='Phase of p0: of the plane wave at the origin, of the standing wave everywhere.',
          tip='Phase of the arriving wave in degrees.'),
    Param('direction', 'choice', '-y', label='Direction of travel', choices=_DIRECTIONS,
          choice_labels=(('+x', 'Along +x'), ('-x', 'Along -x'), ('+y', 'Along +y'), ('-y', 'Along -y'),
                         ('+z', 'Along +z (3D)'), ('-z', 'Along -z (3D)'), ('custom', 'Custom direction')),
          visible_if=_BACKGROUND_WAVE_VISIBLE,
          help='Propagation direction d: an axis, or custom = (direction_x, direction_y, direction_z) normalised '
               '(plane_wave only). +z / -z need a 3D model; geometry axisymmetric: +y or -y only.',
          tip='Direction in which the arriving wave travels.\n\nIn a rotationally symmetric model it must travel '
              'along the axis.'),
    *(Param(f'direction_{axis}', 'float', -1.0 if axis == 'y' else 0.0, label=f'Direction {axis}', unit='1',
            visible_if=(('direction', ('custom',)),),
            help='Component of the custom direction (normalised; direction_z must be 0 in 2D).',
            tip=f'{axis} part of the travel direction; the three parts are scaled to length 1.')
      for axis in 'xyz'),
    Param('plane_position', 'float', 0.0, label='Rigid plane position', unit='m',
          visible_if=(('wave', ('standing_wave',)),),
          help='Coordinate of the rigid plane along the direction axis (y = plane_position for +y / -y).',
          tip='Position of the hard floor or wall that reflects the wave, along the travel direction.'),
    Param('pressure_re', 'float', 0.0, label='Pressure, real part', unit='Pa', field_dependent=True,
          visible_if=(('wave', ('expression',)),),
          help='Real part of p_b (also z in 3D); it should solve the Helmholtz equation of the background medium, '
               'else the mismatch radiates.',
          tip='Real part of the background pressure, as a formula of the coordinates.'),
    Param('pressure_im', 'float', 0.0, label='Pressure, imaginary part', unit='Pa', field_dependent=True,
          visible_if=(('wave', ('expression',)),),
          help='Imaginary part of p_b (phasors exp(+j omega t)), as pressure_re.',
          tip='Imaginary part of the background pressure, as a formula of the coordinates.'),
    Param('background_density', 'float', 1.2, label='Background density', unit='kg/m^3', min=0.0, min_exclusive=True,
          help='Density rho_b of the medium p_b travels in; elements whose 1 / rho or 1 / (rho c^2) differ from the '
               'background by more than 1e-6 (relative) are scatterers (the contrast source).',
          tip='Density of the fluid the arriving wave travels in; 1.2 for air.'),
    Param('background_sound_speed', 'float', 343.0, label='Background sound speed', unit='m/s', min=0.0,
          min_exclusive=True,
          help='c_b: sets k = 2 pi f / c_b of p_b and, with background_density, the medium the contrast is taken '
               'against. Air 343, water 1480.',
          tip='Speed of sound in the fluid the arriving wave travels in; 343 for air, 1480 for water.'),
)
_PRESSURE_PARAMS = (
    Param('pressure', 'float', 1.0, label='Pressure amplitude', unit='Pa', field_dependent=True,
          help='Total pressure held (with a background: p_s = this - p_b); also z in 3D.',
          tip='Pressure held on the selected boundaries.'),
    _phase_param('the held pressure'),
)
_IMPEDANCE_PARAMS = (
    Param('impedance', 'float', None, label='Acoustic impedance', unit='Pa s/m', soft_min=0.0,
          soft_consequence='a wall of negative impedance feeds sound power into the fluid: absorbed powers come out '
                           'negative, resonances can have a negative Q, and where the gain outweighs the losses the '
                           'steady state solved for is not the one a real system settles in', optional=True,
          help='Specific impedance Z = p / v_n (v_n out of the fluid), real, not 0 (a sound-soft wall; < 0, an active '
               'wall, needs model_check); empty = rho c of the adjacent fluid '
               'element, the first-order absorber (no reflection at normal incidence, growing with the angle). Air '
               '413, water 1.48e6.',
          tip='Pressure over the normal velocity at the boundary.\n\nLeave empty for the impedance of the fluid itself, '
              'which absorbs a wave arriving straight on.'),
)
_MOTION_VISIBLE = {quantity: (('quantity', (quantity,)),) for quantity in _MOTION_POWERS}
_MOTION_PARAMS = (
    Param('quantity', 'choice', 'velocity', label='Given quantity', choices=tuple(_MOTION_POWERS),
          choice_labels=(('velocity', 'Normal velocity'), ('acceleration', 'Normal acceleration'),
                         ('displacement', 'Normal displacement')),
          help='Normal motion given, positive into the fluid: velocity v, acceleration a = j omega v or displacement '
               'd = v / (j omega).',
          tip='Whether the speed, acceleration or displacement of the moving wall is given.'),
    Param('velocity', 'float', 1e-3, label='Normal velocity amplitude', unit='m/s', field_dependent=True,
          visible_if=_MOTION_VISIBLE['velocity'],
          help='Into the fluid; also z in 3D.',
          tip='Peak speed of the wall into the fluid.'),
    Param('acceleration', 'float', 1.0, label='Normal acceleration amplitude', unit='m/s^2', field_dependent=True,
          visible_if=_MOTION_VISIBLE['acceleration'],
          help='Into the fluid; also z in 3D.',
          tip='Peak acceleration of the wall into the fluid.'),
    Param('displacement', 'float', 1e-9, label='Normal displacement amplitude', unit='m', field_dependent=True,
          visible_if=_MOTION_VISIBLE['displacement'],
          help='Into the fluid; also z in 3D.',
          tip='Peak displacement of the wall into the fluid.'),
    _phase_param('the wall motion'),
)
_POINT_SOURCE_PARAMS = (
    Param('flow_rate', 'float', 1e-6, label='Volume flow rate', unit='m^3/s', space_units=(('planar', 'm^2/s'),),
          help='Peak Q; 3D free field p = j omega rho Q exp(-j k r) / (4 pi r). Planar: per metre of depth (a line '
               'source); axisymmetric: a point on the axis, else a ring of total rate Q.',
          tip='Volume of fluid pushed out per second at the point, like a tiny pulsating sphere.'),
    _phase_param('the flow rate'),
)
_SIDE_LABELS = (('all', 'Every selected boundary'), ('+x', 'Facing +x'), ('-x', 'Facing -x'), ('+y', 'Facing +y'),
                ('-y', 'Facing -y'), ('+z', 'Facing +z (3D)'), ('-z', 'Facing -z (3D)'))
_SURFACE_PARAMS = (
    Param('side', 'choice', 'all', label='Side', choices=SIDES, choice_labels=_SIDE_LABELS,
          help="'all', or the selected pieces whose outward normal (out of the selected object; an outer face: out of "
               'the domain) has a positive component along the given axis, e.g. +y = the top face of a rectangle '
               '(axisymmetric: +y = +z). +z / -z need a 3D model.',
          tip='Which faces of the selected objects are used, by the direction they face.\n\nFor example the top face '
              'of a disk faces up.'),
    Param('weight', 'float', 1.0, label='Weight', unit='1', field_dependent=True,
          help='psi in int p psi dA (e.g. a mode shape expression); its unit multiplies p_weighted_*.',
          tip='Weight of the weighted pressure integral, e.g. a vibration mode shape.'),
)


# ---- thermoviscous losses (thermoviscous.py) ----
_AIR_VISCOSITY = 1.814e-5        # Pa s, air at 20 C
_AIR_CONDUCTIVITY = 0.0257       # W/(m K)
_AIR_HEAT_CAPACITY = 1005.0      # J/(kg K)
_AIR_GAMMA = 1.4
_AIR_BULK_VISCOSITY = 1.09e-5    # Pa s (~0.6 mu)
_FLUID_PARAMS = (
    Param('dynamic_viscosity', 'float', _AIR_VISCOSITY, label='Dynamic viscosity', unit='Pa s', min=0.0,
          min_exclusive=True,
          help='mu of the fluid (air 1.814e-5, water 1.0e-3); the viscous wavenumber k_v = sqrt(-j omega rho / mu), '
               'boundary-layer thickness delta_v = sqrt(2 mu / (omega rho)), rho the material rho.',
          tip='How sticky the fluid is; 1.8e-5 for air, 1e-3 for water.'),
    Param('thermal_conductivity', 'float', _AIR_CONDUCTIVITY, label='Thermal conductivity', unit='W/(m K)', min=0.0,
          help='kappa of the fluid (air 0.0257, water 0.6); 0 = no thermal losses.',
          tip='How well the fluid conducts heat; 0.026 for air, 0.6 for water.'),
    Param('heat_capacity', 'float', _AIR_HEAT_CAPACITY, label='Heat capacity at constant pressure', unit='J/(kg K)',
          min=0.0, min_exclusive=True,
          help='c_p of the fluid (air 1005, water 4182); thermal wavenumber k_t = sqrt(-j omega rho c_p / kappa).',
          tip='Heat needed to warm one kilogram of the fluid by one kelvin; 1005 for air.'),
    Param('heat_capacity_ratio', 'float', _AIR_GAMMA, label='Ratio of specific heats', unit='1', min=1.0,
          help='gamma = c_p / c_v (air 1.4, water ~1.01); thermal losses scale with gamma - 1. The material '
               'sound_speed is the adiabatic one.',
          tip='Ratio of the heat capacities at constant pressure and volume; 1.4 for air, about 1 for water.'),
)
_BULK_VISCOSITY_PARAM = Param(
    'bulk_viscosity', 'float', _AIR_BULK_VISCOSITY, label='Bulk viscosity', unit='Pa s', min=0.0,
    help='mu_B of the fluid (air ~0.6 mu, water ~2.8e-3); enters the sound diffusivity D = (4/3 mu + mu_B) / rho + '
         '(gamma - 1) kappa / (rho c_p).',
    tip='Extra viscous loss of the fluid under compression; about 0.6 times the dynamic viscosity for air.')
_DUCT_VISIBLE = {shape: (('duct_shape', (shape,)),) for shape in ('slit', 'circular', 'rectangular')}
_NARROW_PARAMS = (
    Param('duct_shape', 'choice', 'slit', label='Duct cross-section', choices=('slit', 'circular', 'rectangular'),
          choice_labels=(('slit', 'Slit between two plates'), ('circular', 'Circular tube'),
                         ('rectangular', 'Rectangular duct')),
          help='Cross-section of the narrow duct the selected region models (its axis along the drawn propagation '
               'direction): slit of gap h (Zwikker-Kosten / Stinson F = tan(k h / 2) / (k h / 2)), circular tube of '
               'radius a (F = 2 J1(k a) / (k a J0(k a))), rectangle width x height (single series over the slit '
               'modes). Low reduced frequency: the cross-section must be small against the wavelength.',
          tip='Shape of the narrow channel across its length.\n\n- Slit: a thin gap between two plates.\n- Circular '
              'tube: a round pipe.\n- Rectangular duct: a pipe of rectangular section.'),
    Param('gap', 'float', 1e-3, label='Slit gap', unit='m', min=0.0, min_exclusive=True,
          visible_if=_DUCT_VISIBLE['slit'], help='Distance h between the two walls of the slit.',
          tip='Distance between the two plates.'),
    Param('radius', 'float', 1e-3, label='Tube radius', unit='m', min=0.0, min_exclusive=True,
          visible_if=_DUCT_VISIBLE['circular'], help='Inner radius a of the tube.', tip='Inner radius of the tube.'),
    Param('width', 'float', 1e-3, label='Duct width', unit='m', min=0.0, min_exclusive=True,
          visible_if=_DUCT_VISIBLE['rectangular'], help='One side a of the rectangular cross-section.',
          tip='One side of the rectangular cross-section.'),
    Param('height', 'float', 1e-3, label='Duct height', unit='m', min=0.0, min_exclusive=True,
          visible_if=_DUCT_VISIBLE['rectangular'], help='The other side b of the rectangular cross-section.',
          tip='Other side of the rectangular cross-section.'),
) + _FLUID_PARAMS
_LOSS_FEATURES = ('narrow_region', 'thermoviscous_boundary_layer', 'fluid_attenuation')


def _fluid(values, bulk=False):
    from .thermoviscous import FluidProperties
    return FluidProperties(viscosity=values['dynamic_viscosity'], conductivity=values['thermal_conductivity'],
                           heat_capacity=values['heat_capacity'], gamma=values['heat_capacity_ratio'],
                           bulk_viscosity=values['bulk_viscosity'] if bulk else 0.0)


def _apply_narrow_region(ctx, solver, feature_spec, values, selection):
    from .thermoviscous import DuctShape
    kind = values['duct_shape']
    size = {'slit': values['gap'], 'circular': values['radius'], 'rectangular': values['width']}[kind]
    shape = DuctShape(kind, size, values['height'] if kind == 'rectangular' else 0.0)
    solver.add_narrow_region(to_host(ctx.domain_mask(selection.entities)), shape, _fluid(values))
    return None


def _apply_fluid_attenuation(ctx, solver, feature_spec, values, selection):
    solver.add_fluid_attenuation(to_host(ctx.domain_mask(selection.entities)), _fluid(values, bulk=True))
    return None


def _apply_boundary_layer(ctx, solver, feature_spec, values, selection):
    solver.add_boundary_layer(_fluid(values), faces=tuple(selection.outer_faces),
                              entities=_boundary_entities(ctx, selection))
    return None


def _validate_losses(vctx, physics_spec, feature_spec, values):
    """Loss features: a reduced frequency sweep is refused (the terms are not polynomial in omega)."""
    study = frequency_response_values(vctx.spec, vctx.registry, vctx.parameters) or {}
    method = study.get('sweep_method', 'direct')
    if method != 'direct':
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"{feature_spec.type} with sweep_method '{method}': the losses depend on sqrt(omega) and Bessel "
                      "functions, which a reduced sweep cannot expand; use sweep_method 'direct'")]
    return []


# ---- expression helpers ----
def point_function(value, parameters):
    """Number, or a function of points (..., d) [m] -> float64 (...) of a resolved field-dependent value (an
    Expression of x, y, z and parameters)."""
    if not isinstance(value, Expression):
        return float(value)
    base = dict(parameters)

    def evaluate(points):
        points = np.asarray(points, dtype=np.float64)
        namespace = dict(base, x=points[..., 0], y=points[..., 1])
        if points.shape[-1] == 3:
            namespace['z'] = points[..., 2]
        values = np.broadcast_to(np.asarray(value.evaluate(namespace, xp=np), dtype=np.float64),
                                 points.shape[:-1]).copy()
        if not np.isfinite(values).all():
            raise ExpressionError(f'{value.text!r} gives non-finite values')
        return values
    return evaluate


def complex_function(value, phase_deg, parameters):
    """Complex number, or a function of points (..., d) -> complex (...), of an amplitude value and a phase [deg]."""
    rotation = cmath.exp(1j * math.radians(float(phase_deg)))
    function = point_function(value, parameters)
    if not callable(function):
        return function * rotation
    return lambda points: function(points) * rotation


def _direction_vector(values, dimensions):
    """Unit direction tuple (dimensions components) of the background direction settings."""
    choice = values['direction']
    if choice == 'custom':
        vector = np.array([values['direction_x'], values['direction_y'], values['direction_z']], dtype=np.float64)
    else:
        vector = np.zeros(3)
        vector['xyz'.index(choice[1])] = 1.0 if choice[0] == '+' else -1.0
    vector = vector[:dimensions]
    norm = float(np.linalg.norm(vector))
    if not norm > 0.0:
        raise ValueError(f'background direction {tuple(vector.tolist())} has no length in this {dimensions}D model')
    return tuple(float(item) for item in vector / norm)


# ---- apply / result callbacks (worker thread) ----
def _three_d(ctx):
    return ctx.domain.grid_kind == TETRAHEDRON_MESH


def _boundary_entities(ctx, selection):
    """Mesh entities (2D edges, 3D faces) of the selected domain objects' outlines / interfaces; None without one."""
    if not selection.objects:
        return None
    return ctx.boundary_faces(selection.objects) if _three_d(ctx) else ctx.boundary_edges(selection.objects)


def _make_boundary_apply(kind):
    """apply of a boundary feature of BOUNDARY_KINDS `kind` on its outer faces and object outlines."""
    def apply(ctx, solver, feature_spec, values, selection):
        options = {}
        if kind == 'pressure':
            options['value'] = complex_function(values['pressure'], values['phase'], ctx.parameters)
        elif kind == 'impedance':
            options.update(impedance=values['impedance'], model_check=reported_elsewhere())   # the param's soft range
        elif kind == 'motion':
            quantity = values['quantity']
            options['value'] = complex_function(values[quantity], values['phase'], ctx.parameters)
            options['power'] = _MOTION_POWERS[quantity]
        for face in selection.outer_faces:
            solver.add_boundary(face, kind, **options)
        entities = _boundary_entities(ctx, selection)
        if entities is not None and len(entities):
            solver.add_boundary(entities, kind, **options)
        return None
    return apply


def _apply_background(ctx, solver, feature_spec, values, selection):
    dimensions = 3 if _three_d(ctx) else 2
    common = dict(density=values['background_density'], sound_speed=values['background_sound_speed'])
    if values['wave'] == 'expression':
        background = BackgroundPressure('expression', real_part=_as_points_callable(values['pressure_re'], ctx),
                                        imaginary_part=_as_points_callable(values['pressure_im'], ctx), **common)
    else:
        amplitude = values['amplitude'] * cmath.exp(1j * math.radians(values['phase']))
        background = BackgroundPressure(values['wave'], amplitude=amplitude,
                                        direction=_direction_vector(values, dimensions),
                                        plane_position=values['plane_position'], **common)
    solver.set_background(background)
    return None


def _as_points_callable(value, ctx):
    """Function of points (..., d) of a resolved field-dependent value (a number becomes a constant one)."""
    function = point_function(value, ctx.parameters)
    if callable(function):
        return function
    return lambda points: np.full(np.shape(points)[:-1], function)


def _apply_obstacle(ctx, solver, feature_spec, values, selection):
    solver.add_obstacle(to_host(ctx.domain_mask(selection.entities)))
    return None


def _point_position(ctx, name):
    return ctx.point_position(name) if _three_d(ctx) else ctx.point(name)


def _single_point(feature_spec, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"feature '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return selection.objects[0]


def _apply_point_source(ctx, solver, feature_spec, values, selection):
    point = _point_position(ctx, _single_point(feature_spec, selection))
    solver.add_point_source(point, values['flow_rate'] * cmath.exp(1j * math.radians(values['phase'])))
    return None


def _apply_probe(ctx, solver, feature_spec, values, selection):
    point = _point_position(ctx, _single_point(feature_spec, selection))
    return solver.add_frequency_probe(point, label=f'Pressure at {feature_spec.name}')


def _probe_result(session, solver, record, feature_spec, options):
    """harmonic_probe_result + sector_rule 'linear' (parity sectors: the drawn point's phasor is the sector mean)."""
    return {**harmonic_probe_result(record), 'sector_rule': 'linear'}


def _apply_surface(ctx, solver, feature_spec, values, selection):
    entities = _boundary_entities(ctx, selection)
    member = to_host(ctx.domain_mask(selection.objects)) if selection.objects else None
    weight = point_function(values['weight'], ctx.parameters)
    return solver.add_surface_monitor(feature_spec.name, faces=tuple(selection.outer_faces), entities=entities,
                                      member=member, side=values['side'], weight=weight)


def _surface_result(session, solver, monitor, feature_spec, options):
    """The monitor's 'xy' result + sector_rule 'linear' (p_mean / p_weighted are linear in p: the sector mean)."""
    return {**solver.surface_result(monitor), 'sector_rule': 'linear'}


# ---- physics factory ----
def _pml_faces(settings_values, three_d=True) -> tuple:
    """Outer faces whose pml_<face> setting is on (z faces only in 3D)."""
    faces = FACES_3D if three_d else FACES
    return tuple(face for face in faces if settings_values.get(f'pml_{face}'))


def _create(ctx, physics_spec, values):
    """PressureAcousticsFEMPhysics (triangles) / PressureAcousticsFEMPhysics3D (tetrahedra) with the 'linear'
    sparse_direct runtime, the element order, the PML (reference frequency: pml_frequency or the lowest study
    frequency) and the model's mirror planes (core.mirror signs of this physics)."""
    from ...model.schema import get_registry
    three_d = _three_d(ctx)
    reference = values['pml_frequency']
    if reference is None:
        band = study_frequency_band(ctx.spec, get_registry(), ctx.parameters)
        reference = None if band is None else band[0]
    options = dict(linear_solver=ctx.solvers(physics_spec.name).get('linear'),
                   pml_faces=_pml_faces(values, three_d), pml_reflection=values['pml_reflection'],
                   pml_frequency=reference, **solver_periodic_arguments(values))
    if three_d:
        from .solver_harmonic_fem3d import PressureAcousticsFEMPhysics3D   # lazy: solver code at create only
        physics = PressureAcousticsFEMPhysics3D(ctx.domain, element_order(values), **options)
    else:
        from .solver_harmonic_fem import PressureAcousticsFEMPhysics
        physics = PressureAcousticsFEMPhysics(ctx.domain, element_order(values), axisymmetric=is_axisymmetric(values),
                                              **options)
    physics.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))   # before the features apply
    return physics


def _domain_requirements(settings_values):
    """The PML padding (pml_cells element sizes on the pml_<face> faces: the triangle ring / tetrahedron shell) and the
    periodic axes (sides meshed alike)."""
    faces, periodic = _pml_faces(settings_values), periodic_axes(settings_values)
    if not faces:
        return DomainRequirements(periodic_axes=periodic)
    cells = int(settings_values.get('pml_cells') or DEFAULT_PML_CELLS)
    return DomainRequirements(boundary_config=PMLPadding({face: cells if face in faces else 0 for face in FACES_3D}),
                              periodic_axes=periodic)


# ---- validation (CPU only) ----
def _outer_faces(vctx, feature):
    """Outer faces in a feature's selection (bad selections: none, reported by the selection checks)."""
    try:
        return [name for name in expand_entities(vctx.spec, feature.selection) if name in FACES_3D]
    except (ValueError, KeyError, TypeError):
        return []


def _pml_issues(vctx, physics_spec, settings_values, path, band):
    """PML faces: z faces in 2D, x_lo axisymmetric, a missing reference frequency, boundary features on PML faces."""
    faces = _pml_faces(settings_values)
    if not faces:
        return []
    issues = []
    if not vctx.spec.is_3d:
        three_d_faces = [face for face in faces if face not in FACES]
        if three_d_faces:
            issues.append(Issue('error', path, f"PML on {', '.join(three_d_faces)}: z faces exist in 3D models only"))
    if is_axisymmetric(settings_values) and 'x_lo' in faces:
        issues.append(Issue('error', path, 'an axisymmetric PML cannot lie on x_lo: that face is the axis (r = 0)'))
    if not settings_values.get('pml_frequency') and not (band and band[0] > 0.0):
        issues.append(Issue('error', path, 'a PML needs a reference frequency: set pml_frequency, or run a '
                                           'frequency_response study (its lowest frequency is the default)'))
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _BOUNDARY_FEATURES + _MIRROR_FEATURE_TYPES:
            held = [face for face in _outer_faces(vctx, feature) if face in faces]
            if held:
                issues.append(Issue('error', feature_path(physics_spec, feature),
                                    f"{feature.type} on the PML face(s) {', '.join(held)}: that face is the inner side "
                                    'of the absorbing layer and takes no condition; select other faces or turn the '
                                    'PML off there'))
    return issues


def _material_issues(vctx, physics_spec, path):
    """Once per model: no material with rho and sound_speed (error); a selected material missing one of them and not
    covered by rigid_obstacle features (warning: the run fails on its fluid elements)."""
    if not reports_model_checks(vctx, physics_spec, TYPE_NAME):
        return []
    obstacles = set()
    for feature in physics_spec.features:
        if feature.enabled and feature.type in ('rigid_obstacle', 'structure_coupling'):   # both leave the fluid
            obstacles.update(vctx.objects(feature.selection))
    issues, carriers = [], 0
    for material, properties, _ in selected_material_data(vctx.spec, unresolved=True):
        if properties is None:   # reported at the material
            carriers += 1
            continue
        rho, speed = (properties.get(name) for name in ('rho', 'sound_speed'))
        plain_rho, plain_speed = plain_number(rho, vctx.parameters), plain_number(speed, vctx.parameters)
        sets_both = (rho is not None and speed is not None and (plain_rho is None or plain_rho > 0.0)
                     and (plain_speed is None or plain_speed > 0.0))
        if sets_both:
            carriers += 1
            continue
        objects = vctx.objects(material.selection)
        if 'all' not in material.selection and objects and set(objects) <= obstacles:
            continue
        issues.append(Issue('warning', ('material', material.name),
                            f"material '{material.name}' lacks rho or sound_speed (> 0), which pressure_acoustics "
                            f"'{physics_spec.name}' needs in every fluid element: the run fails on the elements it "
                            'paints unless a rigid_obstacle feature selects them'))
    if carriers == 0:
        issues.append(Issue('error', path, 'no selected material sets both a density (rho) and a sound speed '
                                           '(sound_speed): nothing carries sound (air: 1.2 kg/m^3, 343 m/s)'))
    return issues


def _resolution_issues(vctx, physics_spec, settings_values, path, band):
    """Warning when the largest element spans more than 1 / _MIN_ELEMENTS_PER_WAVELENGTH of the shortest wavelength
    (slowest plain material sound speed at the highest study frequency)."""
    mesh = vctx.mesh
    if mesh is None or band is None or not band[1] > 0.0:
        return []
    slowest = None
    for _, properties, _ in selected_material_data(vctx.spec):
        speed = plain_number(properties.get('sound_speed'), vctx.parameters)
        if speed and speed > 0.0:
            slowest = speed if slowest is None else min(slowest, speed)
    if slowest is None:
        return []
    order = element_order(settings_values)
    per_wavelength = slowest / band[1] / float(mesh.dx_max)
    minimum = _MIN_ELEMENTS_PER_WAVELENGTH[order]
    if per_wavelength >= minimum:
        return []
    return [Issue('warning', path, f'only {per_wavelength:.3g} elements per shortest wavelength ({slowest:g} m/s at '
                                   f'{band[1]:.6g} Hz over elements up to {float(mesh.dx_max):.4g} m); use >= '
                                   f"{minimum:g} with {'quadratic' if order == 2 else 'linear'} elements or the "
                                   'waves disperse')]


def _parity_sectors_on(vctx) -> bool:
    """True when the study setting parity_sectors resolves on."""
    study = vctx.spec.study
    try:
        params = vctx.registry.study_type(study.type).params
    except (KeyError, ValueError):   # reported at the study
        return False
    values = vctx.values(params, study.settings or {})
    return bool(values and values.get('parity_sectors'))


def _plane_coordinates(vctx) -> dict:
    """{face: coordinate [m]} of the outer faces of a Cartesian domain [0, size] (z faces in 3D); {} when the sizes do
    not resolve (reported at the geometry)."""
    sizes = vctx.domain_size
    if sizes is None:
        return {}
    sizes = (*sizes, vctx.size_z) if vctx.spec.is_3d else tuple(sizes)
    coordinates = {}
    for axis, size in zip('xyz', sizes):
        if size is not None:
            coordinates.update({f'{axis}_lo': 0.0, f'{axis}_hi': float(size)})
    return coordinates


_IMAGE_WAVE_CONSEQUENCE = (
    'the half model solves the mirrored model lit by this wave and by its mirror image together (sign reversed about '
    'an antisymmetry plane), not by the one incident wave: fields and scattered powers are those of the pair')


def _background_mirror_issues(vctx, physics_spec, planes, coordinates):
    """The background wave of the last background_pressure_field against the mirror planes {face: sign of p}: a plane
    wave must travel along every even plane, a standing wave have its rigid plane on an even plane normal to its axis,
    neither is ever odd (refused unless overridden: core.model_check); an expression is not checked (info);
    parity_sectors refuse a background (each sector would need the parity part of p_b)."""
    backgrounds = [feature for feature in physics_spec.features
                   if feature.enabled and feature.type == 'background_pressure_field']
    if not backgrounds:
        return []
    feature = backgrounds[-1]
    path = feature_path(physics_spec, feature)
    issues = []
    if _parity_sectors_on(vctx):
        issues.append(Issue('error', path, 'parity_sectors with a background_pressure_field: a sector run takes the '
                                           'background as it is, not its parity part, so the sectors do not combine '
                                           'to the drawn incident wave; an incident wave even about every plane needs '
                                           'no sectors (switch parity_sectors off), else model the full structure'))
    values = vctx.values(_BACKGROUND_PARAMS, feature.params)
    if not values:   # reported by the param checks
        return issues
    even = sorted(face for face, sign in planes.items() if sign > 0)
    odd = sorted(face for face, sign in planes.items() if sign < 0)
    if values['wave'] == 'expression':
        parts = ([f"even about {', '.join(even)}"] if even else []) + ([f"odd about {', '.join(odd)}"] if odd else [])
        issues.append(Issue('info', path, f"the expression background must be {' and '.join(parts)} (p_b at the "
                                          'mirror image = +p_b / -p_b), which is not checked: otherwise the half '
                                          'model solves the mirrored model lit by p_b and its image'))
        return issues
    wave = values['wave']
    if odd:
        issues.append(refusal_issue(vctx.spec, path, f"a {wave} is never odd about a plane, but {', '.join(odd)} "
                                    f"{'is an' if len(odd) == 1 else 'are'} antisymmetry (odd) mirror plane(s) of "
                                    f"'{physics_spec.name}': use an expression background odd about it, or a symmetry "
                                    'face', _IMAGE_WAVE_CONSEQUENCE))
    try:
        direction = _direction_vector(values, 3 if vctx.spec.is_3d else 2)
    except ValueError:   # reported by _validate_background
        return issues
    scale = max(coordinates.values(), default=0.0)
    for face in even:
        axis = 'xyz'.index(face[0])
        if axis >= len(direction):
            continue
        if wave == 'plane_wave' and abs(direction[axis]) > _PLANE_RTOL:
            issues.append(refusal_issue(vctx.spec, path, f'the plane wave travels with a component '
                                        f'{direction[axis]:.4g} normal to the mirror plane {face}, so its mirror image '
                                        'travels another way and the unfolded model is lit by both: choose a direction '
                                        'along the plane (normal incidence onto it: a standing_wave with its rigid '
                                        'plane on the face), or model the full structure', _IMAGE_WAVE_CONSEQUENCE))
        elif wave == 'standing_wave' and abs(direction[axis]) > 0.5 and face in coordinates:
            plane = coordinates[face]
            if abs(values['plane_position'] - plane) > _PLANE_RTOL * scale:
                issues.append(refusal_issue(vctx.spec, path, f'the standing wave along {face[0]} is even only about '
                                            f"its rigid plane {face[0]} = {values['plane_position']:.10g} m (at every "
                                            f'frequency), not about the mirror plane {face} at {face[0]} = '
                                            f'{plane:.10g} m: set plane_position to {plane:.10g}, or model the full '
                                            'structure', _IMAGE_WAVE_CONSEQUENCE))
    return issues


def _point_source_mirror_issues(vctx, physics_spec, planes, coordinates):
    """Per point source on mirror planes: on an odd one a warning (p = 0 is held there: it radiates nothing), on even
    ones an info (the source coincides with its images: the unfolded model holds 2^n x its flow rate)."""
    scale = max(coordinates.values(), default=0.0)
    size_z = vctx.size_z if vctx.spec.is_3d else None
    issues = []
    for feature in physics_spec.features:
        if not feature.enabled or feature.type != 'point_source':
            continue
        for name in vctx.objects(feature.selection):
            shape = vctx.shapes.get(name)
            if shape is None or shape.kind != 'point':
                continue
            position = {'x': shape.values['x'], 'y': shape.values['y']}
            if size_z is not None:
                position['z'] = point_z(shape.values, size_z)
            on = [face for face in sorted(planes) if face in coordinates and face[0] in position
                  and abs(position[face[0]] - coordinates[face]) <= _PLANE_RTOL * scale]
            odd = [face for face in on if planes[face] < 0]
            if odd:
                issues.append(Issue('warning', feature_path(physics_spec, feature),
                                    f"point '{name}' lies on the antisymmetry (odd) mirror plane {', '.join(odd)}, "
                                    'where p = 0 is held: it radiates nothing (its odd part is zero)'))
            elif on:
                issues.append(Issue('info', feature_path(physics_spec, feature),
                                    f"point '{name}' lies on the mirror plane(s) {', '.join(on)}: the source and its "
                                    f'image(s) coincide, so the unfolded model holds {2 ** len(on)} x its flow rate'))
    return issues


def _mirror_issues(vctx, physics_spec, settings_values, path):
    """Two boundary features on one face (refused). Mirror planes: a boundary feature on an own symmetry
    / antisymmetry face (error), two of those on one face (refused), boundary features (warning) and
    PML (error) on the mirror planes of other physics (own
    faces with a PML: _pml_issues), the background wave and point sources against every plane."""
    own = feature_mirror_faces(vctx.spec, physics_spec)
    issues = own_mirror_face_conflicts(vctx, physics_spec, _BOUNDARY_FEATURES, own)
    issues += face_conflicts(vctx, physics_spec, _MIRROR_FEATURE_TYPES, path)
    issues += face_conflicts(vctx, physics_spec, [kind for kind in _BOUNDARY_FEATURES if kind != _WALL_LAYER], path,
                             holds=lambda feature: feature.type in HELD_PRESSURES, both=BOTH_ON_A_FACE)
    issues += held_face_issues(vctx, physics_spec, HELD_PRESSURES, (_WALL_LAYER,),
                               'the pressure')
    others = [face for face in mirror_faces(vctx.spec) if face not in own]
    issues += mirror_face_issues(vctx, physics_spec, _BOUNDARY_FEATURES, path, _MIRROR_FACE_CONSEQUENCE, faces=others)
    padded = [face for face in others if settings_values.get(f'pml_{face}')]
    if padded:
        issues.append(Issue('error', path, f"PML on {', '.join(padded)}, a mirror plane of the model (of another "
                                           'physics): the pressure would unfold across an absorbing face as across a '
                                           'mirror; turn the PML off there (the face is then sound hard, the even '
                                           'mirror)'))
    planes = mirror_faces(vctx.spec, physics_spec.name)
    if planes:
        coordinates = _plane_coordinates(vctx)
        issues += _background_mirror_issues(vctx, physics_spec, planes, coordinates)
        issues += _point_source_mirror_issues(vctx, physics_spec, planes, coordinates)
    return issues


def _validate(vctx, physics_spec, settings_values):
    """Physics rules: geometry / dimension, scipy, PML, mirror planes, background features, materials, resolution, the
    (r, z) axis."""
    path = ('physics', physics_spec.name)
    if not settings_values:
        return []
    issues = []
    if vctx.spec.is_3d and is_axisymmetric(settings_values):
        issues.append(Issue('error', path, "geometry 'axisymmetric' is a 2D setting: a 3D model is solved in full; set "
                                           'it to planar'))
    if not scipy_available():
        issues.append(Issue('error', path, 'pressure_acoustics factorises with scipy (host SuperLU) or cuDSS on host '
                                           'operators, and scipy is not installed: pip install scipy'))
    band = study_frequency_band(vctx.spec, vctx.registry, vctx.parameters)
    issues.extend(_pml_issues(vctx, physics_spec, settings_values, path, band))
    issues.extend(_mirror_issues(vctx, physics_spec, settings_values, path))
    issues.extend(port_and_cell_issues(vctx, physics_spec, settings_values, path,
                                       _BOUNDARY_FEATURES + _MIRROR_FEATURE_TYPES))
    backgrounds = [feature for feature in physics_spec.features
                   if feature.enabled and feature.type == 'background_pressure_field']
    if len(backgrounds) > 1:
        names = ', '.join(f"'{feature.name}'" for feature in backgrounds)
        issues.append(refusal_issue(
            vctx.spec, feature_path(physics_spec, backgrounds[-1]),
            f'background_pressure_field features {names}: the model has one background wave. Solve one at a time '
            "(disable the others), or give their sum in one with wave 'expression'",
            f"only '{backgrounds[-1].name}' is the background, the others are dropped"))
    issues.extend(_material_issues(vctx, physics_spec, path))
    issues.extend(_resolution_issues(vctx, physics_spec, settings_values, path, band))
    if is_axisymmetric(settings_values) and not vctx.spec.is_3d:
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, 'pressure_acoustics'))
    return issues


def _validate_background(vctx, physics_spec, feature_spec, values):
    """Direction rules: z directions need 3D, axisymmetric needs +y / -y, standing waves need an axis direction, a
    custom direction needs length (and no z component in 2D)."""
    if not values or values.get('wave') == 'expression':
        return []
    path = feature_path(physics_spec, feature_spec)
    direction, three_d = values['direction'], vctx.spec.is_3d
    issues = []
    if direction in ('+z', '-z') and not three_d:
        issues.append(Issue('error', path, f'direction {direction} needs a 3D model; use +y / -y in 2D'))
    if direction == 'custom':
        if values['wave'] == 'standing_wave':
            issues.append(Issue('error', path, 'a standing_wave needs an axis direction (its rigid plane is normal to '
                                               'an axis), not custom'))
        components = [values['direction_x'], values['direction_y']] + ([values['direction_z']] if three_d else [])
        if not any(components):
            issues.append(Issue('error', path, 'the custom direction has no length'))
        if not three_d and values['direction_z']:
            issues.append(Issue('error', path, 'direction_z must be 0 in a 2D model'))
    if is_axisymmetric(vctx.values(_SETTINGS, physics_spec.settings)) and not three_d and direction not in ('+y', '-y'):
        issues.append(Issue('error', path, 'geometry axisymmetric: the background wave must travel along the axis '
                                           '(direction +y or -y); an oblique wave is not rotationally symmetric'))
    return issues


def _validate_mirror_feature(vctx, physics_spec, feature_spec, values):
    """symmetry / antisymmetry: the shared mirror-feature rules (definition_helpers.mirror_feature_issues)."""
    return mirror_feature_issues(vctx, physics_spec, feature_spec, _SETTINGS)


def _validate_surface(vctx, physics_spec, feature_spec, values):
    if values and values.get('side') in ('+z', '-z') and not vctx.spec.is_3d:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"side {values['side']} needs a 3D model; use +y / -y in 2D")]
    return []


# ---- estimates (CPU) ----
def _counts(settings_values, mesh) -> tuple:
    """(order, three_d, scalar dofs of the full-mesh map, stored CSR entries of the operator) of a mesh estimate."""
    order = element_order(settings_values)
    three_d = mesh.kind == TETRAHEDRON_MESH
    dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    entries = int(round(lagrange_entries_per_dof(mesh, order) * dofs))
    return order, three_d, dofs, entries


def _pencil_terms(settings_values, context, three_d) -> tuple:
    """(value bytes of fem.harmonic's stored pencil terms, complex pencil): each term keeps its own dtype, K and M
    complex only with a PML stretch (a PML is never lossless), the real damping term C (Robin 1 / Z edges) only with an
    impedance boundary; a real pencil (neither) combines real values every frequency, so its cuDSS / MUMPS / PARDISO
    factor is real and solves the complex rhs as two real ones (host SuperLU factors HarmonicPencil.reduced: always
    complex)."""
    physics_spec = getattr(context, 'physics_spec', None)
    impedance = physics_spec is not None and any(feature.enabled and feature.type == 'impedance'
                                                 for feature in physics_spec.features)
    stretched = bool(_pml_faces(settings_values, three_d))
    term_bytes = COMPLEX128_BYTES if stretched else FLOAT64_BYTES
    # loss features add complex frequency_terms values at the pencil's slots: the factor is complex, the terms not
    losses = bool(_loss_term_count(context))
    return (term_bytes, term_bytes) + ((FLOAT64_BYTES,) if impedance else ()), stretched or impedance or losses


def _loss_term_count(context) -> int:
    """Loss matrices X_k of the enabled loss features (thermoviscous.loss_terms: a narrow region and a boundary layer 2
    per (rho, c) group, an attenuation 1; one group assumed)."""
    return (2 * _enabled(context, 'narrow_region', 'thermoviscous_boundary_layer')
            + _enabled(context, 'fluid_attenuation'))


# per loss term and stored operator entry: the full CSR, its system restriction and its aligned value copy (int32 index
# + float64 value each), plus the complex128 combined values of a frequency (uncalibrated: a bound, the members are a
# subset of the elements)
_LOSS_BYTES_PER_ENTRY = 3 * (INT32_BYTES + FLOAT64_BYTES)
_LOSS_ITEM = 'thermoviscous loss terms (per frequency)'


def _recipe_terms(settings_values, context, three_d, cudss) -> tuple:
    """harmonic_frequency_items' term_value_bytes: the DevicePencil's stored terms on cuDSS (_pencil_terms), K and M
    on the host route (its constant counts the damping gather)."""
    terms = _pencil_terms(settings_values, context, three_d)[0]
    return terms if cudss else terms[:2]


def _memory_estimate(settings_values, mesh, context):
    """Per-element state; host SuperLU factor (none on cuDSS), pencil copies, vectors and assembly COO (uncalibrated);
    on cuDSS the kept DevicePencil, rhs buffer, solution and publish maps (run items), one solve's vectors and p_b of a
    publish (transients) and the factor outside the pool; pencil terms and cuDSS / MUMPS / PARDISO factors real without
    PML and impedance (_pencil_terms)."""
    if mesh.kind not in _GRIDS:   # refused by validation
        return MemoryEstimate()
    order, three_d, dofs, entries = _counts(settings_values, mesh)
    elements = int(mesh.n_elements)
    back_end = resolved_back_end(context.solvers)
    cudss = back_end in CUDSS_BACK_ENDS
    mixed_factor = back_end == 'cudss_mixed'
    dimensions = 3 if three_d else 2
    term_value_bytes, complex_pencil = _pencil_terms(settings_values, context, three_d)
    # the HarmonicSystem's factor, refreshed per frequency on one plan and kept for the session (no CSR copies in the
    # pool beside the DevicePencil, whose maps hold the planned values)
    factors = (((solver_item('linear', 'cuDSS factor of K + j omega C - omega^2 M'), dofs, entries,
                 COMPLEX128_BYTES if complex_pencil else FLOAT64_BYTES, dimensions, mixed_factor),)
               if cudss else ())
    if joined(settings_values, context):   # ports / periodic faces: one joined host matrix per frequency instead
        return _joined_memory(settings_values, mesh, context, back_end or 'superlu')
    local = _LOCAL_DOFS[(dimensions, order)]
    factor = 0 if cudss else mesh_superlu_bytes(mesh, order, dofs, entries, complex_values=True)
    # a MUMPS / PARDISO back end: the symmetric LDL^T of the HostPencil values (real without PML / impedance) at the
    # counted fill + its own copies (refactorised per frequency on its
    # analysis, factorize_pencil previous=)
    host_direct = linear_host_direct_at(context, dofs)
    factor_items = [(solver_item('linear', 'complex SuperLU factor (counted fill)'), factor)]
    pencil_items = []   # the job's copies of the K, C, M values the factorisations combine per frequency
    if host_direct is not None:
        label, kind = factor_label(host_direct), 'complex' if complex_pencil else 'real'
        superlu = host_counted_lu_bytes(mesh_factor_entries(mesh, order, dofs), dofs)
        if not complex_pencil:
            superlu *= FLOAT64_CSR_ENTRY_BYTES / COMPLEX128_CSR_ENTRY_BYTES
        factor_items = [(solver_item('linear', f'{kind} {label} LDL^T factor (counted fill)'),
                         int(superlu * superlu_bytes_scale(host_direct, symmetric=True,
                                                           complex_values=complex_pencil))),
                        (solver_item('linear', f'{label} solver copies (equilibrated operator, row scale; mixed: GMRES '
                                               'vectors)'),
                         solver_host_bytes(dofs, entries, complex_values=complex_pencil, symmetric=True,
                                           library=host_direct, mixed=host_direct_precision(host_direct) == 'mixed'))]
        # fem.harmonic's sparse_direct.HostPencil: the reduced term values in their own dtype, full pattern (the zero
        # damping term is not kept)
        pencil_items = [(solver_item('linear', f'{label} host pencil terms (K, M (+ C) values on the free pattern)'),
                         sum(term_value_bytes) * entries)]
    # fem.harmonic on a cuDSS back end keeps the reduced K, M (+ C) values on the device (sparse_direct.DevicePencil)
    # and keeps a direct solve's solution there (R6, dropped before the next factorisation): complex128 full-numbering
    # values, int32 free / fixed ids
    shown_items, transient_items, solve_items, solve_transients = [], [], [], []
    if cudss:
        pencil_items = [(solver_item('linear', 'device pencil terms, index maps and per-frequency transients'),
                         device_pencil_bytes(entries, term_value_bytes, symmetric=True))]
        # the plan's rhs buffer and row scale (run) and one solve's vectors (mixed: the GMRES-IR basis and directions,
        # freed when the solve returns); a real factor solves the complex rhs as its two real parts, so the vectors are
        # complex-sized either way (as membrane's frequency response)
        solve_items = [(solver_item('linear', 'cuDSS rhs buffer and row scale'),
                        solve_buffer_bytes(dofs, COMPLEX128_BYTES, mixed_factor))]
        solve_transients = [(CUDSS_SOLVE_PHASE, solver_item('linear', 'cuDSS solve vectors (mixed: the GMRES basis)'),
                             solve_peak_bytes(dofs, COMPLEX128_BYTES, mixed_factor))]
        shown_items = [('kept device solution (complex128 + int32 ids per full dof)',
                        KEPT_SOLUTION_BYTES_PER_DOF * dofs),
                       # the device publish (R6): int32 element dofs, active dof / element masks, the centroid basis
                       ('device publish maps (element dofs, active masks, centroid basis)',
                        INT32_BYTES * local * elements + dofs + elements + FLOAT64_BYTES * local)]
        if _enabled(context, 'background_pressure_field'):   # p_b at the dof points, uploaded per publish and freed
            # after it (the fused kernel: no other)
            transient_items.append(('shown fields', 'device background nodal values (complex128)',
                                    COMPLEX128_BYTES * dofs))
    assembled = [('complex pencil copies (CSR)', _HOST_CSR_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries),
                 ('full-numbering complex vectors', _HOST_VECTORS_PER_DOF * COMPLEX128_BYTES * dofs)]
    loss_terms = _loss_term_count(context)
    if loss_terms:   # thermoviscous.LossOperators (kept with the system) and a frequency's combined values
        assembled.append(('thermoviscous loss operators (uncalibrated bound)',
                          loss_terms * _LOSS_BYTES_PER_ENTRY * entries + COMPLEX128_BYTES * entries))
    assembly = ('assembly COO (transient, complex128)', 3 * COMPLEX128_BYTES * local * local * elements)
    reduced = reduced_sweep_memory_items(   # basis, adjoint copies, sketch (+ modal basis)
        context, dofs, entries, joined_expansions(context) if coupled(context) else None)
    labels = {'factor': [label for label, _ in factor_items], 'pencil': [label for label, _ in pencil_items],
              'shown': [label for label, _ in shown_items] + [label for _, label, _ in transient_items],
              'assembled': [label for label, _ in assembled], 'assembly': assembly[0],
              'reduced': [label for label, _ in reduced[:3]], 'modes': [label for label, _ in reduced[3:]],
              'solve': [label for label, _ in solve_items] + [label for _, label, _ in solve_transients]}
    host_items = (*factor_items, *(pencil_items if host_direct is not None else ()), *assembled, assembly, *reduced)
    run_items = (*(pencil_items if cudss else ()), *solve_items, *shown_items)
    return MemoryEstimate.from_items(
        ((f'element state ({len(STATE_NAMES)} x float32)', len(STATE_NAMES) * FLOAT32_BYTES * elements),),
        host_items=host_items, run_items=run_items, transient_items=(*transient_items, *solve_transients),
        **cudss_external(factors),
        methods=(_sweep_method(settings_values, mesh, context, back_end or 'superlu', labels, factors),))


def _joined_memory(settings_values, mesh, context, back_end):
    """_memory_estimate with sound ports or periodic faces (joined_solve): every frequency assembles P^H A P and the
    port border on the host and factorises it as a complex matrix (factorize_host: LDL^T without a Bloch phase, else a
    general LU); no pencil copies for the back end and no device solution kept; with a structure_coupling its own
    items hold the factor."""
    order, three_d, dofs, entries = _counts(settings_values, mesh)
    size = joined_size(settings_values, mesh, context, dofs, entries)
    rows, stored, symmetric = size['rows'], size['entries'], size['symmetric']
    kind = 'LDL^T' if symmetric else 'LU (Bloch phase: not symmetric)'
    dimensions, elements = 3 if three_d else 2, int(mesh.n_elements)
    mixed = back_end == 'cudss_mixed'
    host_direct = linear_host_direct_at(context, dofs)
    triangle = mesh_factor_entries(mesh, order, dofs, periodic=size['periodic']) + size['border_factor']
    factors, factor_items, solve_items, solve_transients = (), [], [], []
    if coupled(context):
        pass   # definition_coupling._memory_estimate: the monolithic factor is the only one
    elif back_end in CUDSS_BACK_ENDS:
        factors = ((solver_item('linear', f'cuDSS {kind} factor of the joined matrix'), rows, stored, COMPLEX128_BYTES,
                    dimensions, mixed, symmetric),)
        solve_items = [(solver_item('linear', 'cuDSS copies of the joined matrix'),
                        operator_copy_bytes(rows, stored, COMPLEX128_BYTES, symmetric=symmetric, mixed=mixed)),
                       (solver_item('linear', 'cuDSS rhs buffer and row scale'),
                        solve_buffer_bytes(rows, COMPLEX128_BYTES, mixed))]
        solve_transients = [(CUDSS_SOLVE_PHASE, solver_item('linear', 'cuDSS solve vectors (mixed: the GMRES basis)'),
                             solve_peak_bytes(rows, COMPLEX128_BYTES, mixed))]
    elif host_direct is not None:
        label = factor_label(host_direct)
        factor_items = [(solver_item('linear', f'complex {label} {kind} factor (counted fill)'),
                         int(host_counted_lu_bytes(triangle, rows)
                             * superlu_bytes_scale(host_direct, symmetric=symmetric, complex_values=True))),
                        (solver_item('linear', f'{label} solver copies (equilibrated operator, row scale; mixed: GMRES '
                                               'vectors)'),
                         solver_host_bytes(rows, stored, complex_values=True, symmetric=symmetric, library=host_direct,
                                           mixed=host_direct_precision(host_direct) == 'mixed'))]
    else:
        factor_items = [(solver_item('linear', 'complex SuperLU factor (counted fill)'),
                         superlu_host_bytes(triangle, rows, stored))]
    assembled = [('complex pencil copies (CSR)', _HOST_CSR_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries),
                 ('joined matrices (ties, port border)',
                  _JOINED_CSR_COPIES * COMPLEX128_CSR_ENTRY_BYTES * stored),
                 ('full-numbering complex vectors', _HOST_VECTORS_PER_DOF * COMPLEX128_BYTES * dofs)]
    loss_terms = _loss_term_count(context)
    if loss_terms:
        assembled.append(('thermoviscous loss operators (uncalibrated bound)',
                          loss_terms * _LOSS_BYTES_PER_ENTRY * entries + COMPLEX128_BYTES * entries))
    local = _LOCAL_DOFS[(dimensions, order)]
    assembly = ('assembly COO (transient, complex128)', 3 * COMPLEX128_BYTES * local * local * elements)
    reduced = list(reduced_sweep_memory_items(context, rows, stored, joined_expansions(context)))
    if not coupled(context):   # else definition_coupling._memory_estimate
        reduced += joined_sweep_items(settings_values, mesh, context, rows, stored)
    labels = {'factor': [label for label, _ in factor_items], 'pencil': [], 'shown': [],
              'assembled': [label for label, _ in assembled], 'assembly': assembly[0],
              'reduced': [label for label, _ in reduced], 'modes': [],
              'solve': [label for label, _ in solve_items] + [label for _, label, _ in solve_transients]}
    return MemoryEstimate.from_items(
        ((f'element state ({len(STATE_NAMES)} x float32)', len(STATE_NAMES) * FLOAT32_BYTES * elements),),
        host_items=(*factor_items, *assembled, assembly, *reduced), run_items=tuple(solve_items),
        transient_items=tuple(solve_transients), **cudss_external(factors),
        methods=(_sweep_method(settings_values, mesh, context, back_end, labels, factors, symmetric),))


def _enabled(context, *types) -> int:
    """Enabled features of these types of the estimated physics (0 without its physics_spec)."""
    physics_spec = getattr(context, 'physics_spec', None)
    return 0 if physics_spec is None else sum(feature.enabled and feature.type in types
                                              for feature in physics_spec.features)


# ---- teaching fields of _sweep_method (TeX subset: core.solve_method module docstring); solver_harmonic_fem and
# fem.harmonic headers
_HELMHOLTZ = (r'-\nabla \cdot \left( \frac{1}{\rho} \nabla p \right) - \frac{\omega^{2}}{\rho c^{2}} p &= j \omega q, '
              r'\qquad \mathbf{v} = \frac{j}{\omega \rho} \nabla p')
_HELMHOLTZ_SYMBOLS = (
    (r'p', 'complex sound pressure amplitude [Pa]: the unknown; the pressure varies as Re(p e^(j omega t))'),
    (r'\rho, c', 'density [kg/m^3] and speed of sound [m/s] of the fluid'),
    (r'q', 'volume source rate [1/s] (point sources)'),
    (r'\mathbf{v}', 'particle velocity [m/s]'),
    (r'\omega', 'angular frequency [rad/s]'))
_PRESSURE_MATRICES = (r'K_{ij} &= \int \frac{1}{\rho} \nabla \varphi_{i} \cdot \nabla \varphi_{j} \, dA, \qquad '
                      r'M_{ij} = \int \frac{\varphi_{i} \varphi_{j}}{\rho c^{2}} \, dA, \qquad C_{ij} = \oint '
                      r'\frac{\varphi_{i} \varphi_{j}}{Z} \, ds')
_PRESSURE_MATRICES_SYMBOLS = (
    (r'\varphi_{i}', 'element function of unknown i: 1 at its node, 0 at the others, a polynomial on each element'),
    (r'K, M', 'stiffness and mass matrix; in the absorbing layers the coordinates are stretched by a complex factor'),
    (r'C, Z', 'damping of the impedance walls and their impedance [Pa s/m] (none without such a wall)'))
_PRESSURE_SYSTEM = r'\left( K + j \omega C - \omega^{2} M \right) \mathbf{p} &= \mathbf{f}(\omega)'
_PRESSURE_SYSTEM_SYMBOLS = (
    (r'\mathbf{p}', 'the pressure at every node (and edge midpoint when quadratic)'),
    (r'\mathbf{f}(\omega)', 'sources, wall motions and the incoming wave at this frequency'))
# thermoviscous losses (thermoviscous.LossOperators through frequency_terms): the effective density / bulk modulus of
# narrow regions and attenuating fluid, the boundary-layer wall term, and the per-frequency sum they add to the system
_HELMHOLTZ_LOSSY = (r'-\nabla \cdot \left( \frac{1}{\rho_{e}(\omega)} \nabla p \right) - '
                    r'\frac{\omega^{2}}{K_{e}(\omega)} p &= j \omega q, \qquad \mathbf{v} = \frac{j}{\omega \rho_{e}} '
                    r'\nabla p')
_HELMHOLTZ_LOSSY_SYMBOLS = (
    (r'\rho_{e}(\omega), K_{e}(\omega)', 'effective density and bulk modulus: rho and rho c^2 of the fluid, complex '
                                         'and frequency-dependent in narrow regions (viscous and thermal losses of '
                                         'slits and ducts) and in fluid with attenuation'),)
_BOUNDARY_LAYER = (r'v_{n} &= \frac{\nabla_{t}^{2} p}{j \omega \rho \lambda_{v}} + \frac{j \omega \left( \gamma - 1 '
                   r'\right) p}{\rho c^{2} \lambda_{t}}, \qquad \lambda_{v, t} = \frac{1 + j}{\delta_{v, t}}')
_BOUNDARY_LAYER_SYMBOLS = (
    (r'v_{n}', 'velocity into a wall with a thermoviscous boundary layer (rigid, isothermal)'),
    (r'\nabla_{t}^{2} p', 'second derivative of the pressure along the wall'),
    (r'\gamma', 'heat capacity ratio of the fluid'),
    (r'\lambda_{v}, \lambda_{t}', 'viscous and thermal boundary-layer wavenumbers'),
    (r'\delta_{v, t}', 'viscous and thermal boundary-layer thicknesses, which shrink as one over the square root of '
                       'the frequency'))
_PRESSURE_SYSTEM_LOSSY = (r'\left( K + j \omega C - \omega^{2} M + \sum_{k} g_{k}(\omega) L_{k} \right) \mathbf{p} &= '
                          r'\mathbf{f}(\omega)')
_LOSS_SUM_SYMBOLS = (
    (r'L_{k}', 'fixed matrix of loss term k, assembled once: the unit stiffness or mass of the elements of a narrow '
               'region or of an attenuating fluid, or the stiffness and mass along a boundary-layer wall'),
    (r'g_{k}(\omega)', 'its complex coefficient, evaluated at each frequency'))
_VELOCITY = r'\mathbf{v} &= \frac{j}{\omega \rho} \nabla p'
_VELOCITY_SYMBOLS = ((r'\mathbf{v}', 'particle velocity, from the pressure gradient of each element'),)
_VELOCITY_LOSSY = r'\mathbf{v} &= \frac{j}{\omega \rho_{e}} \nabla p'
_VELOCITY_LOSSY_SYMBOLS = _VELOCITY_SYMBOLS + (
    (r'\rho_{e}', "effective density (rho outside narrow regions): a narrow region shows the mean velocity of the "
                  "duct's cross-section"),)


_JOINED_TEXT = (' The unknowns of two periodic faces are then joined: one side is the other times the phase step of '
                'the sound between two cells. Each wave a sound port carries adds one unknown, its strength, so that '
                'the port lets exactly these waves out.')


def _sweep_method(settings_values, mesh, context, back_end, labels, factors, symmetric=True) -> SolveMethod:
    """SolveMethod of the frequency_response sweep (solve_frequency_response / plan_frequency_response on fem.harmonic)
    over _memory_estimate's labels; the run-time labels are those its time recipe books for this mesh and sweep."""
    order, three_d, dofs, entries = _counts(settings_values, mesh)
    study = frequency_response_values(context.spec, context.registry, context.parameters) or {}
    method = study.get('sweep_method', 'direct')
    cudss = back_end in CUDSS_BACK_ENDS
    pml = bool(_pml_faces(settings_values, three_d))
    background = bool(_enabled(context, 'background_pressure_field'))
    device = cudss and not joined(settings_values, context)
    build, per_frequency = _host_item_labels(settings_values, mesh, method, device, background,
                                             records=bool(_enabled(context, 'frequency_probe', 'surface_pressure')),
                                             losses=bool(_loss_term_count(context)))
    frequencies = study_frequencies(study) if study else []
    centre = 0.5 * (min(frequencies) + max(frequencies)) if frequencies else None
    element = f"{'quadratic' if order == 2 else 'linear'} {'tetrahedra' if three_d else 'triangles'}"
    loss_terms = _loss_term_count(context)
    losses = ('' if not loss_terms else ' The thermoviscous loss term gets a fixed matrix too.' if loss_terms == 1
              else f' Each of the {loss_terms} thermoviscous loss terms gets a fixed matrix too.')
    assemble = MethodStep(
        'assemble', 'Turn the equations into matrices',
        f'Once, when the model is built: the {element} link each of the {dofs:,} pressure unknowns to its neighbours '
        f'(about {entries / max(dofs, 1):.0f} entries per row), which gives a stiffness and a mass matrix'
        + (', complex in the absorbing layers' if pml else '') + '.' + losses + ' Each frequency only combines them.',
        creates=(HeldObject(labels['assembly'], until='assemble'), *labels['assembled']), work=build,
        equation=_PRESSURE_MATRICES.replace('dA', 'dV') if three_d else _PRESSURE_MATRICES,
        symbols=_PRESSURE_MATRICES_SYMBOLS, diagram='fem_tet' if three_d else f'fem_p{order}')
    system, system_symbols = _PRESSURE_SYSTEM, _PRESSURE_SYSTEM_SYMBOLS
    if loss_terms:   # solver_harmonic_fem: LossOperators through frequency_terms, evaluated per frequency
        system, system_symbols = _PRESSURE_SYSTEM_LOSSY, system_symbols + _LOSS_SUM_SYMBOLS
    combine = MethodStep(
        'combine', 'Combine the matrices at each frequency',
        ('The stiffness and mass values are copied to the graphics card once; each factorisation combines them there '
         'for its frequency.' if device else
         'Each factorisation first combines stiffness and mass into the one matrix of its frequency.')
        + (' The loss coefficients depend on the frequency in no simple way, so they are evaluated at each frequency '
           'and their loss matrices, with complex coefficients, added to that matrix.' if loss_terms else '')
        + (' The sources and the incoming wave give the right-hand side of that frequency.'
           if method == 'direct' else '')
        + (_JOINED_TEXT if joined(settings_values, context) else ''),
        creates=tuple(labels['pencil']), work=per_frequency['combine'], equation=system, symbols=system_symbols)
    solver_steps = frequency_sweep_steps(
        'linear', back_end, study=study, symmetric=symmetric, centre=centre,
        solution='One solve gives the complex sound pressure at every unknown for that frequency.',
        factor=tuple(labels['factor']) + tuple(label for label, *_ in factors), solve=tuple(labels['solve']),
        reduced=tuple(labels['reduced']),
        modes=tuple(labels['modes']))
    fields = MethodStep(
        'fields', 'Write the fields back to the mesh',
        'The pressure of a shown frequency becomes the pressure and velocity on the elements: the result you plot. '
        'The probes and surface results record every frequency.',
        creates=tuple(labels['shown']), work=per_frequency['fields'],
        equation=_VELOCITY_LOSSY if loss_terms else _VELOCITY,
        symbols=_VELOCITY_LOSSY_SYMBOLS if loss_terms else _VELOCITY_SYMBOLS)
    set_up = (f'The sound pressure is solved for at the {dofs:,} nodes and edge midpoints of the {element}'
              if order == 2 else f'The sound pressure is solved for at the {dofs:,} nodes of the {element}')
    set_up += ('. The build already assembles the stiffness and mass matrices once'
               + (' and the source terms of the incoming wave' if background else '') + '.')
    equation, symbols = _HELMHOLTZ, _HELMHOLTZ_SYMBOLS
    if loss_terms:
        equation = _HELMHOLTZ_LOSSY
        symbols = (*symbols[:2], *_HELMHOLTZ_LOSSY_SYMBOLS, *symbols[2:])
        if _enabled(context, 'thermoviscous_boundary_layer'):
            equation += r' \\ ' + _BOUNDARY_LAYER
            symbols += _BOUNDARY_LAYER_SYMBOLS
    return SolveMethod((assemble, combine, *solver_steps, fields), set_up=set_up, equation=equation,
                       symbols=symbols, diagram='fem_tet' if three_d else f'fem_p{order}')


def _host_item_labels(settings_values, mesh, method, cudss, background, records, losses=False) -> tuple:
    """(build labels, {'combine': labels, 'fields': labels}) of the run-time items _time_estimate books besides the
    'linear' role for this mesh and sweep method (records: probes or surface monitors enabled), taken from the recipe
    functions themselves."""
    order, three_d, dofs, entries = _counts(settings_values, mesh)
    elements = int(mesh.n_elements)
    sweep = {'method': method, 'solves': 1.0, 'solves_kind': 'exact', 'factorizations': 1.0,
             'factorizations_kind': 'exact'}
    pml = bool(_pml_faces(settings_values, three_d))
    if three_d:
        build = scalar_harmonic_build_items_3d(mesh, order, elements=elements, dofs=dofs, stored_entries=entries,
                                               pml_elements=float(elements) if pml else 0.0)
    else:
        build = scalar_harmonic_build_items(mesh, order, elements=elements, dofs=dofs, stored_entries=entries,
                                            axisymmetric=is_axisymmetric(settings_values), pml=pml)
    build = tuple(item.label for item in build) + ((_BACKGROUND_OPERATORS_ITEM,) if background and not three_d else ())
    # harmonic_frequency_items: the direct sweep's solve bookkeeping first, then the pencil set-up / reduction
    frequency = [item.label for item in harmonic_frequency_items(dofs, entries, sweep, device_pencil=cudss,
                                                                 term_value_bytes=(8, 8))]
    bookkeeping = frequency[:1] if method == 'direct' else []
    combine = tuple(frequency[len(bookkeeping):])
    fields = tuple(bookkeeping)
    if losses:
        combine += (_LOSS_ITEM,)
    if method == 'direct' and not three_d:
        combine += (_LOADS_ITEM,)
        fields += (_SHOWN_ITEM,) + ((_RECORDS_ITEM,) if records else ())
    return build, {'combine': combine, 'fields': fields}


# run-time recipe of the triangle host work beside definition_helpers' shared harmonic counts, counted from
# solver_harmonic_fem (bytes read + written): per full-numbering dof and frequency of each (j omega)^p load (scale, sum),
# of the background wave (values at the dof points, window mask, load sum, held offsets), of a shown solution (copy,
# background, total); per element of the shown state (centroid gather + basis dot per local dof, mask, |p| / Re / Im,
# float32 casts); per stored entry of the background source operators' two host products; dof points per dof (build)
_LOAD_BYTES_PER_DOF = 80
_BACKGROUND_BYTES_PER_DOF = 290
_BACKGROUND_OPERATOR_BYTES = 56
_SHOW_BYTES_PER_DOF = 130
_SHOW_BYTES_PER_LOCAL = 56
_SHOW_BYTES_PER_ELEMENT = 160
_DOF_POINT_BYTES = 80
_EDGE_LOAD_NUMPY_CALLS = 30   # one assemble_edge_load / precomputed edge quadrature (background faces, impedances)
_PROBE_NUMPY_CALLS = 15
_SURFACE_NUMPY_CALLS = 40
# labels of the triangle host items (_triangle_host_items), named by the solve method's steps
_BACKGROUND_OPERATORS_ITEM = 'background source operators (bounded: every element)'
_LOADS_ITEM = 'frequency loads and background (per frequency)'
_SHOWN_ITEM = 'shown fields (per field frequency)'
_RECORDS_ITEM = 'probe and surface records (per frequency)'


def _triangle_host_items(settings_values, mesh, context, order, dofs, entries, sweep, cudss) -> tuple:
    """Host items on triangles: the build at finalize (scalar_harmonic_build_items + the background source operators,
    bounded by every element; timed by the assembly_seconds counter), the DevicePencil set-up / host reduced operators
    and per frequency the solve bookkeeping (harmonic_frequency_items), loads and background, shown fields, records."""
    physics_spec = getattr(context, 'physics_spec', None)

    def enabled(*types) -> int:
        return 0 if physics_spec is None else sum(feature.enabled and feature.type in types
                                                  for feature in physics_spec.features)
    seconds = ('solvers', context.name, 'counters', 'assembly_seconds')
    axisymmetric = is_axisymmetric(settings_values)
    pml_faces = [face for face in FACES if settings_values.get(f'pml_{face}')]
    pml, elements = bool(pml_faces), int(mesh.n_elements)
    items = list(scalar_harmonic_build_items(
        mesh, order, elements=elements, dofs=dofs, stored_entries=entries, axisymmetric=axisymmetric, pml=pml,
        counter=('solvers', context.name, 'counters', 'assemblies'), seconds_counter=seconds))
    background = enabled('background_pressure_field') > 0
    if background:   # _source_operators (no PML stretch, real coefficients) and the dof points
        local, axis = (3 if order == 1 else 6), int(axisymmetric)
        term = dict(elements=elements, dofs=dofs, order=order, pml=False, axisymmetric=axisymmetric, value_bytes=8)
        items.append(te.TimeItem(
            _BACKGROUND_OPERATORS_ITEM, 'setup', 1.0, 'bounded',
            (te.HostStream(dof_map_bytes(elements * local, order) + _DOF_POINT_BYTES * dofs),
             *element_term_ops(degree=max(2 * order - 2 + axis, 2), kind='stiffness', **term),
             *element_term_ops(degree=2 * order + axis, kind='mass', **term)), seconds_counter=seconds))
    items += harmonic_frequency_items(dofs, entries, sweep, device_pencil=cudss,
                                      term_value_bytes=_recipe_terms(settings_values, context, False, cudss))
    items += _loss_time_items(context, entries, sweep)
    if sweep['method'] != 'direct':
        return tuple(items)
    loads = enabled('point_source', 'vibrating_boundary')
    stream = (_LOAD_BYTES_PER_DOF * loads + (_BACKGROUND_BYTES_PER_DOF if background else 0)) * float(dofs)
    edge_loads = 0
    if background:   # source operator products (bounded by every entry), a flux load per open face and impedance
        stream += _BACKGROUND_OPERATOR_BYTES * float(entries)
        open_faces = [face for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')
                      if face not in pml_faces and not (axisymmetric and face == 'x_lo')]
        edge_loads = len(open_faces) + enabled('impedance')
    items.append(te.TimeItem(_LOADS_ITEM, 'solve', sweep['solves'],
                             sweep['solves_kind'], (te.HostStream(stream),
                                                    numpy_calls(10 + 5 * loads + _EDGE_LOAD_NUMPY_CALLS * edge_loads))))
    local = 3 if order == 1 else 6
    items.append(te.TimeItem(_SHOWN_ITEM, 'frequency', sweep['field_points'], 'bounded', (
        te.HostStream(_SHOW_BYTES_PER_DOF * float(dofs)
                      + (_SHOW_BYTES_PER_LOCAL * local + _SHOW_BYTES_PER_ELEMENT) * float(elements)),
        te.Transfer(3.0 * FLOAT32_BYTES * elements), numpy_calls(25))))
    probes, surfaces = enabled('frequency_probe'), enabled('surface_pressure')
    if probes or surfaces:
        items.append(te.TimeItem(_RECORDS_ITEM, 'solve', sweep['solves'],
                                 sweep['solves_kind'],
                                 (numpy_calls(_PROBE_NUMPY_CALLS * probes + _SURFACE_NUMPY_CALLS * surfaces),)))
    return tuple(items)


def _tetrahedron_host_items(settings_values, mesh, context, order, dofs, entries, sweep, cudss) -> tuple:
    """Host items on tetrahedra: the build at finalize (scalar_harmonic_build_items_3d: affine reference forms, the PML
    shell of pml_cells x h_max by quadrature; timed by the assembly_seconds counter), the DevicePencil set-up / per
    frequency solve bookkeeping (harmonic_frequency_items); background terms and post-processing are not estimated."""
    faces = _pml_faces(settings_values)
    thickness = int(settings_values.get('pml_cells') or DEFAULT_PML_CELLS) * float(mesh.dx_max)
    elements = int(mesh.n_elements)
    items = list(scalar_harmonic_build_items_3d(
        mesh, order, elements=elements, dofs=dofs, stored_entries=entries,
        pml_elements=shell_element_fraction(mesh, faces, thickness) * elements,
        counter=('solvers', context.name, 'counters', 'assemblies'),
        seconds_counter=('solvers', context.name, 'counters', 'assembly_seconds')))
    items += harmonic_frequency_items(dofs, entries, sweep, device_pencil=cudss,
                                      term_value_bytes=_recipe_terms(settings_values, context, True, cudss))
    items += _loss_time_items(context, entries, sweep)
    return tuple(items)


def _loss_time_items(context, entries, sweep) -> tuple:
    """Per frequency the combination of the loss terms' values (LossOperators.system_matrix: one complex multiply-add
    per term and stored entry, a CSR wrap; the extra block then takes the pencil's slot route): bounded by every stored
    entry. Their one-off assembly is inside the build's assembly_seconds."""
    terms = _loss_term_count(context)
    if not terms:
        return ()
    return (te.TimeItem(_LOSS_ITEM, 'solve', sweep['solves'], sweep['solves_kind'],
                        (te.HostStream(terms * 3.0 * COMPLEX128_BYTES * float(entries)), numpy_calls(10 + 6 * terms))),)


def _time_estimate(settings_values, mesh, context):
    """The study's harmonic_factorizations (one per frequency_response frequency, or a reduced sweep's) of the
    'linear' role (complex; real on a pencil route without PML / impedance, two real rhs per solve; host SuperLU
    factorize_host; cuDSS: run backend, device refactorisations; factor / solve scale the FEM fill
    FEM_FILL_FACTOR(_3D), as the memory estimate) at the full-map dofs, a reduced
    sweep's back substitutions and basis items; the host work on triangles (_triangle_host_items: build, DevicePencil,
    per-frequency loads, fields, records) and tetrahedra (_tetrahedron_host_items: build, DevicePencil; background
    terms and post-processing not estimated); a modal basis' shift-invert is not estimated."""
    if mesh.kind not in _GRIDS:   # refused by validation
        return te.TimeEstimate(not_estimated=('pressure_acoustics on a rectangular-cell mesh',))
    order, three_d, dofs, entries = _counts(settings_values, mesh)
    one_system = joined(settings_values, context) or coupled(context)
    sweep = frequency_sweep_counts(context, joined_expansions(context) if one_system else None)
    cudss = resolved_back_end(context.solvers) in CUDSS_BACK_ENDS
    fill = FEM_FILL_FACTOR_3D[order] if three_d else FEM_FILL_FACTOR   # the FEM operator over the 5- / 7-point curves
    # a pencil route (cuDSS, MUMPS / PARDISO) factors a real pencil real: the complex rhs as two real solves; host
    # SuperLU factors the complex HarmonicPencil.reduced
    pencil_route = cudss or host_direct_back_end(context.solvers) is not None
    complex_factor = _pencil_terms(settings_values, context, three_d)[1] or not pencil_route
    unknowns, stored, general, cudss_pencil = float(dofs), float(entries), 1.0, cudss
    if joined(settings_values, context):   # a complex host matrix per frequency; a general LU is twice an LDL^T
        size = joined_size(settings_values, mesh, context, dofs, entries)
        unknowns, stored, complex_factor, cudss_pencil = float(size['rows']), float(size['entries']), True, False
        general = 2.0 if pencil_route and not size['symmetric'] else 1.0
    if coupled(context):   # structure_coupling: one complex monolithic factor (bounded) instead
        (unknowns, stored), complex_factor = coupled_size(mesh, order), True
    linear = context.solver_work('linear', unknowns=unknowns, nnz=stored,
                                 value_bytes=COMPLEX128_BYTES if complex_factor else FLOAT64_BYTES,
                                 rhs=1.0 if complex_factor else 2.0, dimensions=3 if three_d else 2,
                                 solves=sweep['solves'],
                                 solves_kind=sweep['solves_kind'], factorizations=sweep['factorizations'],
                                 factorizations_kind=sweep['factorizations_kind'], factor_scale=general * fill,
                                 solve_scale=general * fill,
                                 **({'device_values': cudss_pencil} if cudss else {'backend': 'cpu'}))
    missing = ('pressure_acoustics 3D background terms and post-processing',) if three_d else ()
    host = (_tetrahedron_host_items if three_d else _triangle_host_items)(settings_values, mesh, context, order, dofs,
                                                                          entries, sweep, cudss_pencil)
    if sweep['eigenpairs']:
        missing += ('modal basis shift-invert (private eigen solver)',)
    return te.combine((te.TimeEstimate((*host, *reduced_sweep_time_items(sweep, dofs)), not_estimated=missing),
                       linear))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    """GUI text of the discretisation on mesh_kind (validation covers the rest)."""
    order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
    if mesh_kind in FREE_MESH_KINDS:
        return (f'Finite elements ({order}) for the complex sound pressure, solved directly (no iteration) per '
                'frequency. Absorbing layers grow outside the drawn region; rigid obstacles are left out of the mesh '
                'solve.', [])
    return ('Needs a triangle mesh (2D) or a tetrahedron mesh (3D).', ['rectangular-cell meshes are not supported'])


# ---- type ----
_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
_FEATURES = (
    FeatureType('background_pressure_field', 'Background pressure field', 'domain_condition', None,
                params=_BACKGROUND_PARAMS, validate=_validate_background, apply=_apply_background, grids=_GRIDS,
                summary='An incoming sound wave, such as a plane wave or a wave reflected by a floor. The solution is '
                        'then the field scattered by the structure, and the total pressure is the two together.',
                description='Scattered-field formulation: the unknown is p_s, total p = p_s + p_b in the window (a PML '
                            'absorbs p_s only). p_b is assumed to solve the background medium exactly, so the source '
                            'is only where the model differs: elements of other material (the contrast), '
                            'rigid_obstacle outlines (n . grad p_s = -n . grad p_b), outer faces (every non-PML face '
                            'is a total-field condition: 0 for a symmetry plane of p_b, e.g. the floor of a standing '
                            'wave) and total-field impedance / held values (p_s = given - p_b). One per physics '
                            '(several are refused). Probes and surface results add p_b exactly; p_* fields hold the nodal '
                            'p_s + p_b, p_s_* the scattered part.'),
    FeatureType('rigid_obstacle', 'Rigid obstacle', 'domain_condition', 'domain', apply=_apply_obstacle, grids=_GRIDS,
                summary='Makes the selected domains immovable and impenetrable for sound; sound reflects from their '
                        'surface.',
                description='The selected elements are left out of the solve (fields 0 there); their outline is sound '
                            'hard (n . grad p = 0 for the total field). For solids and thin plates (no structural '
                            'back-action).'),
    FeatureType('sound_hard', 'Sound hard wall', 'boundary_condition', 'boundary', allow_interior=False,
                apply=_make_boundary_apply('hard'), grids=_GRIDS,
                summary='A rigid wall: no air moves through it. Every outer edge is a sound-hard wall unless something '
                        'else is set there.',
                description='n . grad p = 0 (total field): the default of every outer face without a PML or other '
                            'condition (the symmetry feature makes such a face a model mirror plane). Two '
                            'conditions on one outer face are refused.'),
    FeatureType('sound_soft', 'Sound soft boundary', 'boundary_condition', 'boundary',
                apply=_make_boundary_apply('soft'), grids=_GRIDS,
                summary='A pressure-release surface where the sound pressure is zero, like the surface of water seen '
                        'from below.',
                description='p = 0 (total field; with a background p_s = -p_b). The later held value wins shared '
                            'nodes.'),
    FeatureType('prescribed_pressure', 'Pressure', 'boundary_condition', 'boundary', params=_PRESSURE_PARAMS,
                apply=_make_boundary_apply('pressure'), grids=_GRIDS,
                summary='Holds the sound pressure on the selected boundaries at a given amplitude and phase.',
                description='p = pressure exp(j phase) (total field); along a PML side the wall stays sound hard. The '
                            'later held value wins shared nodes.'),
    FeatureType('impedance', 'Impedance', 'boundary_condition', 'boundary', params=_IMPEDANCE_PARAMS,
                apply=_make_boundary_apply('impedance'), validate=validate_impedance, grids=_GRIDS,
                summary='A boundary that absorbs part of the sound, given by its acoustic impedance; empty absorbs a '
                        'wave arriving straight on completely.',
                description='Robin condition n_out . grad p / rho = -j omega p / Z on the total field.'),
    FeatureType('vibrating_boundary', 'Vibrating wall', 'boundary_condition', 'boundary', params=_MOTION_PARAMS,
                apply=_make_boundary_apply('motion'), grids=_GRIDS,
                summary='A wall moving back and forth with a given velocity, acceleration or displacement, like a '
                        'loudspeaker membrane or a piston.',
                description='Inward normal motion as a load: n_out . grad p / rho = j omega v_in (velocity), = a_in '
                            '(acceleration), = -omega^2 d_in (displacement); the wall is sound hard otherwise.'),
    FeatureType(_SYMMETRY, 'Symmetry', 'boundary_condition', 'boundary', allow_interior=False,
                apply=_make_boundary_apply('hard'), validate=_validate_mirror_feature, grids=_GRIDS,
                summary='Makes the selected domain edges mirror planes, so only half (or a quarter) of a structure '
                        'that is the same on both sides of them needs to be drawn.',
                description='Even mirror plane on outer faces (x_lo ... z_hi): the face is sound hard (n . grad p = 0, '
                            'as an unset face; the total field with a background, so the solve is unchanged) and '
                            'becomes a model mirror plane (core.mirror): fields unfold p even across it (v normal to '
                            'it odd; Unfold mirror planes, Results.field(unfold=True)) and field derived values '
                            'reaching it add the signed image (even fields integrate x 2, odd ones to 0). Feature '
                            'results count the unfolded structure: a surface_pressure '
                            'selection reaching the plane doubles its area, weight_integral and p_weighted (the weight '
                            'mirrored onto the image; p_mean is the mean over both halves), a selected outer face that '
                            'is the plane counts once; object outline pieces lying on the plane are dropped by every '
                            'boundary feature and surface_pressure (inside the unfolded object); a point source on the '
                            'plane coincides with its image, so the unfolded model holds twice its flow rate '
                            '(validation info). With a background_pressure_field the incident wave must itself be even '
                            'about the plane: a plane wave travelling along it, or a standing wave whose rigid plane '
                            'is the face or whose axis lies along it (validation errors otherwise; an expression is '
                            'not checked). Errors: another pressure_acoustics boundary feature or a PML on the face, '
                            "the x_lo axis (it unfolds without a feature) and the x_hi cylinder r = r_max (no mirror "
                            "image) of geometry 'axisymmetric', a polar domain, another physics with mirror bc "
                            'settings (EM) that does not set the face symmetric / antisymmetric. parity_sectors swaps '
                            'it with antisymmetry. symmetry and antisymmetry on one face are refused.'),
    FeatureType(_ANTISYMMETRY, 'Antisymmetry', 'boundary_condition', 'boundary', allow_interior=False,
                apply=_make_boundary_apply('soft'), validate=_validate_mirror_feature, grids=_GRIDS,
                summary='Makes the selected domain edges mirror planes across which the sound pressure changes sign, '
                        'for the half of a structure whose sound field is opposite on the two sides.',
                description='Odd mirror plane on outer faces (x_lo ... z_hi): p = 0 is held on the face (sound soft, '
                            'the total field; with a background p_s = -p_b there) and the face becomes a model mirror '
                            'plane of sign -1 (core.mirror): fields unfold p odd (v normal to it even). Feature '
                            'results count the unfolded structure: a surface_pressure selection reaching the plane '
                            'doubles its area and weight_integral, while its p_mean / p_weighted get no part from that '
                            'plane (p cancels with its image); a point source on the plane radiates nothing '
                            '(validation warns). Derived values reaching the plane add the signed image, so integrals '
                            'of p_re / p_im give 0 and of |p|^2 x 2. A background_pressure_field '
                            'must be odd about the plane: a plane or standing wave never is (validation error), an '
                            'expression is not checked. With symmetry it gives parity_sectors (a source without '
                            'definite parity runs both; frequency_probe and surface_pressure combine as linear '
                            'phasors; a background is refused). Other errors as symmetry.'),
    FeatureType('narrow_region', 'Narrow region acoustics', 'domain_condition', 'domain', params=_NARROW_PARAMS,
                apply=_apply_narrow_region, validate=_validate_losses, grids=_GRIDS,
                summary='Treats the selected domains as narrow channels (slits, thin tubes or small rectangular '
                        'ducts) whose walls slow and damp the sound through viscosity and heat exchange, without '
                        'meshing the thin layers at the walls.',
                description='Low-reduced-frequency (Zwikker-Kosten / Stinson) homogenised duct: per frequency the '
                            'selected fluid elements take the complex 1 / rho_eff = (1 - F_v) / rho and 1 / K_eff = '
                            '(1 + (gamma - 1) F_t) / (rho c^2), F the field function of the cross-section at the '
                            'viscous / thermal wavenumber (physics/acoustics/thermoviscous.py header), rho / c the '
                            'material rho / sound_speed. The drawn region is the duct axis (its length and cross-'
                            'section area per metre / per ring as drawn), its transverse size the feature dimension. '
                            'Velocity fields there are the cross-section means. Window elements only (a PML continues '
                            'lossless); one complex factor per frequency (no reduced sweeps). Exact in the LRF limit '
                            '(selftest pressure_acoustics_thermoviscous_duct).'),
    FeatureType('thermoviscous_boundary_layer', 'Thermoviscous boundary layer impedance', 'boundary_condition',
                'boundary', params=_FLUID_PARAMS, apply=_apply_boundary_layer, validate=_validate_losses,
                grids=_GRIDS,
                summary='Adds the viscous and thermal losses of the thin layer at rigid walls, where the fluid sticks '
                        'and keeps the wall temperature, without meshing that layer.',
                description='Boundary-layer impedance of a rigid isothermal wall (Pierce; Berggren 2018): the normal '
                            'velocity into the wall lap_t p / (j omega rho lambda_v) + j omega (gamma - 1) p / (rho c^2 '
                            'lambda_t), lambda = (1 + j) / delta, delta_v = sqrt(2 mu / (omega rho)), delta_t = '
                            'sqrt(2 kappa / (omega rho c_p)); weak form -int grad_t q . grad_t p / (rho lambda_v) ds - '
                            'omega^2 int (gamma - 1) q p / (rho c^2 lambda_t) ds on the selected outer faces (window '
                            'side) and object outlines, rho / c of the adjacent fluid element; outline pieces with no '
                            'fluid on either side (an obstacle standing on the floor or on another obstacle) are '
                            'dropped. Valid while the layer '
                            'thickness is small against the duct width and wall curvature radius; it adds to any other '
                            'condition on the wall (keep it on sound-hard or vibrating walls: the weighted '
                            'surface_pressure on a vibrating_boundary then holds the radiated and the viscous / '
                            'thermal resistance). Triangles (planar and axisymmetric: '
                            'the exact tangential derivative along each edge) and tetrahedra (3D: the surface gradient '
                            'of the trace on each affine face, fem.assembly3d.assemble_face_stiffness_3d; selftest '
                            'pressure_acoustics_thermoviscous_duct_3d).'),
    FeatureType('fluid_attenuation', 'Fluid attenuation', 'domain_condition', 'domain',
                params=_FLUID_PARAMS + (_BULK_VISCOSITY_PARAM,), apply=_apply_fluid_attenuation,
                validate=_validate_losses, grids=_GRIDS,
                summary='Adds the slow damping of sound travelling through the bulk of the selected fluid (classical '
                        'absorption by viscosity and heat conduction).',
                description='Classical (Stokes-Kirchhoff) attenuation: 1 / K_eff = 1 / (rho (c^2 + j omega D)), D = '
                            '(4/3 mu + mu_B) / rho + (gamma - 1) kappa / (rho c_p); a plane wave decays as exp(-alpha '
                            'x), alpha ~ omega^2 D / (2 c^3) for omega D << c^2 (no relaxation absorption). Window '
                            'elements only; one complex factor per frequency (no reduced sweeps).'),
    FeatureType('point_source', 'Point source', 'source', 'point', params=_POINT_SOURCE_PARAMS,
                object_kinds=('point',), max_entities=1, apply=_apply_point_source, validate=validate_points_inside,
                grids=_GRIDS,
                summary='A small pulsating source at a point, sending sound equally in all directions.',
                description='Monopole Q exp(j phase): the load j omega Q phi_i(x0) (axisymmetric: divided by 2 pi, '
                            'the per-radian solve). Must lie in a fluid element.'),
    FeatureType('frequency_probe', 'Pressure probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='xy', apply=_apply_probe, result=_probe_result, validate=validate_points_inside,
                grids=_GRIDS,
                summary='Records the complex sound pressure at a point at every frequency of the study.',
                description="Complex pressure at the point vs frequency [Hz]: series p_re, p_im, p_abs, p_phase "
                            '(total, p_b exact) and p_s_re ... (scattered; = p without a background) [Pa]; 0 in a '
                            'rigid obstacle.'),
    FeatureType('surface_pressure', 'Surface pressure', 'monitor', 'boundary', params=_SURFACE_PARAMS,
                result_kind='xy', apply=_apply_surface, result=_surface_result, validate=_validate_surface,
                grids=_GRIDS,
                summary='The mean sound pressure over selected surfaces, such as the top or bottom face of an object, '
                        'and a weighted integral of it, at every frequency.',
                description='Series vs frequency [Hz]: p_mean_re / _im / _abs / _phase = int p dA / int dA [Pa] and '
                            'p_weighted_* = int p weight dA (Pa m^2; planar Pa m per metre of depth; axisymmetric '
                            'whole rings) over the selected outer faces (window side) and object outlines / '
                            'interfaces on side; extras area [m^2, planar m], weight_integral, side. p is continuous, '
                            'so side picks faces, not a field side; p_b enters exactly. E.g. |<p_top> - <p_bottom>| / '
                            'p_max by a derived curve of two features (side +y, -y).'),
    *STRUCTURE_COUPLING_FEATURES,
    *SOUND_PORT_FEATURES,
)

PRESSURE_ACOUSTICS = PhysicsType(
    name=TYPE_NAME,
    label='Pressure Acoustics, frequency domain',
    default_instance_name=INSTANCE_NAME,
    family='',
    group='structural',
    spaces_2d=('planar', AXISYMMETRIC),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    summary='Sound in air or water at given frequencies: the steady sound pressure around obstacles, with absorbing '
            'boundaries, incoming waves and pressure probes, or the sound let through by a wall or a silencer. Planar, '
            'rotationally symmetric or 3D.',
    description='Frequency-domain pressure acoustics: -div(grad p / rho) - omega^2 p / (rho c^2) = j omega q (exp(+j '
                'omega t), peak amplitudes), p the complex pressure, rho / c the material rho and sound_speed (every '
                'fluid element needs both > 0; losses: impedance, PML and the narrow_region, '
                'thermoviscous_boundary_layer and fluid_attenuation features, whose complex frequency-dependent terms '
                'join each factorisation). Complex Lagrange P2 / P1 on '
                'triangles (planar or axisymmetric) or tetrahedra (3D). K and M are assembled once; each frequency is '
                "one complex symmetric factorisation by the linear role (back_end 'auto': cudss_mixed on the gpu "
                'backend with nvmath-python, pardiso (pydiso) or mumps (python-mumps) on the cpu backend from the '
                "sizes of sparse_direct's back_end help, else host SuperLU). Outer faces default to sound hard; "
                'the symmetry / antisymmetry features make outer faces even / odd model mirror '
                'planes (sound hard / soft); boundary features act on the window edge of outer faces and on object '
                'outlines (2D) / interfaces (3D). Probe and surface series per frequency are complex: <c>_re / _im / '
                '_abs / _phase. v_* = j grad p / (omega rho) per element. The structure_coupling feature solves '
                'a solid_mechanics (triangles) or solid_mechanics_3d (tetrahedra) solid with the fluid in one '
                'monolithic system per frequency (two-way). Sound insulation, silencers and gratings: sound_port on '
                'two outer faces sends a plane wave in at any angle, absorbs exactly what leaves and reports '
                'reflection, transmission, absorption and transmission loss; periodic_x / _y / _z make the window one '
                'cell of a repeated structure (Bloch phase; also with a structure_coupling in 2D). '
                'Snapshots per frequency are labelled "f = '
                '<Hz> Hz".',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    material_schema=dict(ACOUSTIC_HARMONIC_SCHEMA),
    state_fields=tuple(FIELD_INFOS[name] for name in STATE_NAMES),
    output_fields=tuple(FIELD_INFOS.values()),
    supported_studies=(FREQUENCY_RESPONSE_STUDY,),
    default_study={'type': FREQUENCY_RESPONSE_STUDY,
                   'settings': {'frequency_start': 100.0, 'frequency_stop': 1000.0, 'n_frequencies': 10}},
    create=_create,
    domain_requirements=_domain_requirements,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    dimensions=(2, 3),
    solver_roles={'linear': PRESSURE_LINEAR_ROLE},
    frequency_sweep_methods=('direct', 'adaptive', 'modal'),   # fem.harmonic plan_reduced (modal: no damping terms)
    backends=('gpu', 'cpu'),   # host assembly and factorize_host either way; the state arrays on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
)


def _selftest_cases():
    """The pressure_acoustics SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_harmonic import HARMONIC_SELFTEST_CASES
    from .selftests_reduced_sweep import REDUCED_SWEEP_CASES
    from .selftests_coupling import COUPLING_SELFTEST_CASES
    from .selftests_coupling3d import COUPLING_3D_SELFTEST_CASES
    from .selftests_sound_ports import SOUND_PORT_CASES
    from .selftests_thermoviscous import THERMOVISCOUS_SELFTEST_CASES
    return (HARMONIC_SELFTEST_CASES + SOUND_PORT_CASES + REDUCED_SWEEP_CASES + THERMOVISCOUS_SELFTEST_CASES
            + COUPLING_SELFTEST_CASES + COUPLING_3D_SELFTEST_CASES)


def register(registry):
    """The pressure_acoustics type, then its selftest loader."""
    registry.register_physics(PRESSURE_ACOUSTICS)
    registry.register_selftests(_selftest_cases)
