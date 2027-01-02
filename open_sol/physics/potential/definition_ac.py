"""Model-layer definition of the 'electric_currents_ac' physics type (frequency-domain electric currents: the complex
admittivity sigma(omega) + j omega eps0 eps(omega) with the materials' dielectric dispersion (static sigma_dc / eps_dc
plus the dispersion properties, core.dielectric_dispersion), the potential on triangles (planar / axisymmetric) or
tetrahedra; grounds, voltage / current / floating / circuit terminals, prescribed currents
(definition_boundary_currents), probes, the admittance_matrix feature (definition_matrices), line_parameters
(definition_line_parameters), validation, estimates, scalars) and its selftest loader; registered by
definition.register (this module imports definition's sigma_dc / eps_dc Params, so the two stay field by field equal).
The create builds PotentialACFEMPhysics (solver_ac_fem.py). Imports no cupy at module level."""
from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.dielectric_dispersion import (ACTIVE_MEDIUM_CONSEQUENCE, DEBYE_POLE_COLUMNS,
                                           LORENTZ_POLE_COLUMNS)
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES, MemoryEstimate, combine)
from ...core.mirror import feature_mirror_faces, mirror_faces
from ...core.model_check import ERROR
from ...fem.diffusion import lagrange_entries_per_dof, painted_fraction
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, DISCRETIZATION_PARAM, DISCRETIZATION_SETTING,
                                         MAGNETIC_AC_DIRECT_BACK_ENDS, coupling_target, element_order, face_conflicts,
                                         geometry_param, is_axisymmetric, linear_solver_cudss, merged_materials,
                                         mirror_face_issues, mirror_feature_issues, numpy_calls,
                                         own_mirror_face_conflicts, plain_number, spec_merged_materials, superlu_sized,
                                         validate_points_inside)
from ...model.definition_force import force_scalars_help, with_force_scalars
from ...model.definition_infinite import has_infinite_elements
from ...model.definition_periodic import apply_periodic_conditions, closed_axes, enabled_periodic, periodic_mesh_axes
from ...model.field_laws import field_laws, rebuilt_by_state
from ...model.schema import (STATIONARY_STUDY, SURFACE_KINDS, FeatureType, Issue, Param, PhysicsType, feature_path,
                             model_check_level,
                             refusal_issue, resolve_values)
from ...solvers.direct_estimates import (SPLU_3D_LIMIT_UNKNOWNS, SPLU_3D_WARN_UNKNOWNS, SPLU_LIMIT_UNKNOWNS,
                                         SPLU_WARN_UNKNOWNS, mesh_factor_entries)
from ...solvers.host_direct import host_library_remedy
from ...solvers.roles import SolverRole
from ...solvers.sparse_direct import scipy_available
from ..circuit_feature import (EXTERNAL_CIRCUIT_FEATURE, external_circuit_feature, frequency_analyses,
                               validate_circuit_drive)
from ..harmonic_direct import cudss_ldlt_estimate_items, host_ldlt_factor_items
from .definition import (MATERIAL_PROPERTIES as _DC_MATERIAL_PROPERTIES, field_law_memory_item,
                         piezoresistive_memory)
from .breakdown_time import (AC_BREAKDOWN_FEATURE, AC_BREAKDOWN_SCALARS_HELP, with_ac_breakdown_scalars,
                             with_ac_breakdown_time)
from .forces import AC_FORCE_FEATURE
from .definition_boundary_currents import (CURRENT_DENSITY_FEATURE, MIRROR_SOURCE_CONSEQUENCE, SURFACE_TEXT,
                                           SCALARS_HELP as CURRENT_SCALARS_HELP, ac_current_source_feature,
                                           current_density_feature, current_scalar_names)
from .definition_ferroelectric import ferroelectric_refusal
from .definition_contact_layers import (SCALARS_HELP as FILM_SCALARS_HELP, apply_contact_layers,
                                        contact_layer_build_time, contact_layer_feature, contact_layer_scalar_names)
from .moving_geometry import moving_mesh_target
from .definition_shells import (SCALARS_HELP as SHELL_SCALARS_HELP, current_shell_feature, current_shell_scalar_names,
                                with_shell_build_time)
from .definition_line_parameters import LINE_PARAMETERS_FEATURE, LINE_PARAMETERS_FEATURE_TYPE, line_memory, line_time
from .definition_matrices import (ADMITTANCE_MATRIX_FEATURE, admittance_matrix_feature, admittance_memory_items,
                                  matrix_column_count)
from .definition_unset import CURRENTS_AC_UNSET_VALUES
from .open_boundaries import antiperiodic_cut, infinite_elements_feature, open_boundary_solve_text, periodic_feature
from .piezoresistive import (OPTIONAL_PIEZORESISTIVE_SCHEMA, PIEZORESISTIVE_ARRAYS, RESISTIVITY_CHANGE_SLOT,
                             piezoresistive_coupled)
from .fields_ac import (ACTIVE_POLE_TEXT, CURRENTS_AC_3D_FIELD_INFOS, CURRENTS_AC_FIELD_INFOS, CURRENTS_AC_SCHEMA,
                        DISPERSION_ARRAYS, DISPERSION_PROPERTY_NAMES, EXTERIOR_CURRENT_KEYS,
                        NEGATIVE_EPS_INF_CONSEQUENCE, OPTIONAL_DISPERSION_SCHEMA, POLE_TABLE_PROPERTIES,
                        PROBE_COMPONENTS, RELAXATION_ARRAYS, TERMINAL_DRIVES, TERMINAL_RESULT_KEYS,
                        TERMINAL_RESULT_UNITS, element_field_names)

CURRENTS_AC_TYPE_NAME = 'electric_currents_ac'   # = selftests_ac.CURRENTS_AC_TYPE_NAME (not imported)
_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
_BOUNDARY_FEATURES = frozenset({'ground', 'terminal'})
# The 'linear' job: one complex symmetric factor per operator (magnetic.circuit.RecycledFactor: LDL^T); Automatic on
# the gpu backend with nvmath-python a double cuDSS factor, else host SuperLU (or a host direct back end).
CURRENTS_AC_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                     setting_choices={'back_end': MAGNETIC_AC_DIRECT_BACK_ENDS},
                                     auto_back_ends={TRIANGLE_MESH: 'cudss', TETRAHEDRON_MESH: 'cudss'})
SYMMETRY_FEATURE = 'symmetry'   # core.mirror.MIRROR_FEATURES of electric_currents_ac / _transient: mirror planes
# a ground / terminal on a mirror plane another physics makes (mirror_face_issues; the type's own symmetry faces refuse
# it: own_mirror_face_conflicts)
_MIRROR_FACE_CONSEQUENCE = (
    'the unfolded model then holds a sheet electrode in the plane with the domain on both sides (its current x 2 per '
    'plane counts both); an antisymmetric bias about the plane (the odd mirror of V - V_face) is not unfolded: '
    'unfolded fields and doubled totals of this physics then do not hold')
_OPERATOR_PROPERTY_NAMES = ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz', 'eps_dc', 'eps_dc_xx',
                            'eps_dc_yy', 'eps_dc_zz', *DISPERSION_ARRAYS)


# ---- settings ----
_FREQUENCY_PARAM = Param(
    'frequency', 'float', 1e3, label='Frequency', unit='Hz', min=0.0, follows_parameters=True,
    help='omega = 2 pi f of the admittivity sigma(omega) + j omega eps0 eps(omega) (sigma_dc / eps_dc, plus the '
         "materials' dispersion: eps_dc_loss, relaxation_*, debye_poles, lorentz_poles, drude_tau). One frequency per "
         'build: sweep it with a parameter (a reused sweep build follows a parameters-only value, keeps the factor '
         'plan and re-assembles the operator per frequency; a factor serves one frequency). Quasi-static: '
         'no induction (curl E = 0), sizes << c / f; the conduction / displacement crossover is f = sigma / (2 pi '
         'eps0 eps). 0 Hz: stationary DC conduction (sigma_dc only; every window element needs sigma_dc > 0, a run '
         "error otherwise); the values are DC values, not peak phasors (q_joule = sigma E^2, power = V I), and an "
         "external circuit uses its sources' DC values (inductors short, capacitors open).",
    tip='Frequency of the alternating voltages and currents.\n\nAt low frequency conductors carry the current; at high '
        'frequency the permittivity (displacement current) takes over in poor conductors.')
_THICKNESS_PARAM = Param(
    'thickness', 'float', 1.0, label='Out-of-plane thickness', unit='m', min=0.0, min_exclusive=True,
    visible_if=(('geometry', ('planar',)),),
    help='2D planar runs: terminal currents, impedances, joule_loss, dielectric_loss and electric_energy are those of '
         'a slab this thick (the per-metre values x thickness). Ignored when axisymmetric (whole rings) and in 3D.',
    tip='Depth of the drawn cross-section along z; terminal currents and impedances are those of this thickness.')
_GEOMETRY_PARAM = geometry_param(
    'currents in the (x, y) plane of a slab `thickness` deep (terminal currents in A)',
    'currents in (r, z) planes of a body of revolution; terminal currents, joule_loss, dielectric_loss and '
    'electric_energy are whole rings',
    'currents flow in the drawing plane; results are those of the out-of-plane thickness.',
    'Currents flow in the (r, z) plane; results are those of the whole ring.')
_SETTINGS = (_GEOMETRY_PARAM, _FREQUENCY_PARAM, _THICKNESS_PARAM, DISCRETIZATION_PARAM)


# ---- material vocabulary: the electric_currents / electrostatics Params per axis (diagonal tensors only) ----
def _dc_params(kind):
    wanted = {'currents': ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz'),
              'electrostatics': ('eps_dc', 'eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz')}[kind]
    return tuple(param for param in _DC_MATERIAL_PROPERTIES[kind] if param.name in wanted)


# ---- dielectric dispersion (core.dielectric_dispersion; arrays and names: fields_ac): optional per-element arrays and
# per-region pole tables; eps_dc stays the static permittivity, so every response is 1 at 0 Hz ----
_DISPERSION_FORMULA = (
    'eps(omega) = eps_dc - j eps_dc_loss + relaxation_delta_eps (H - 1) + the debye_poles / lorentz_poles terms, H = '
    '1 / (1 + (j omega relaxation_tau)^(1 - relaxation_alpha))^relaxation_beta (exp(+j omega t): lossy Im eps < 0)')


def _dispersion_property(name, label, unit, help_text, tip, maximum=None, min_exclusive=False, active=False):
    """A dispersion material property: optional float (field / state dependent), its own optional array; >= 0 (> 0:
    min_exclusive), with active a negative value (a medium with gain) refused unless overridden."""
    bounds = ({'soft_min': 0.0, 'soft_consequence': ACTIVE_MEDIUM_CONSEQUENCE} if active else
              {'min': 0.0, 'max': maximum, 'min_exclusive': min_exclusive})
    return Param(name, 'float', None, label=label, unit=unit, help=help_text, tip=tip, optional=True,
                 field_dependent=True, state_dependent=True, expands_to=(name,), **bounds)


_POLE_PARAMS = (
    Param('debye_poles', 'table', None, label='Debye relaxation poles', soft_min=0.0,
          soft_consequence=ACTIVE_MEDIUM_CONSEQUENCE, optional=True, columns=DEBYE_POLE_COLUMNS,
          help='Debye relaxations [[delta_eps, tau], ...] of the material: each adds delta_eps (1 / (1 + j omega tau) '
               '- 1) to eps(omega) (' + _DISPERSION_FORMULA + '); tau > 0 (a run error otherwise). Their strengths '
               'count in eps_inf = eps_dc - sum delta_eps (see relaxation_delta_eps). For multi-pole fits of measured '
               'spectra, beside or instead of the relaxation_* term. Read per material region at build (a swept '
               'parameter in it rebuilds per value). electric_currents_transient steps each pole as an auxiliary '
               'polarisation (tau dP/dt + P = eps0 delta_eps E) and refuses a negative strength.',
          tip='Dielectric relaxations of the material, one per line: the drop of the permittivity and its relaxation '
              'time. The permittivity falls by the drop around a frequency set by the time (the shorter the time, '
              'the higher the frequency), and the material absorbs there.\n\nThe static relative permittivity '
              'stays the value at low frequency.'),
    Param('lorentz_poles', 'table', None, label='Lorentz resonances', soft_min=0.0,
          soft_consequence=ACTIVE_MEDIUM_CONSEQUENCE, optional=True, columns=LORENTZ_POLE_COLUMNS,
          help='Resonances [[delta_eps, omega_0, gamma], ...] (rad/s): each adds delta_eps (omega_0^2 / (omega_0^2 - '
               'omega^2 + j omega gamma) - 1) to eps(omega) (' + _DISPERSION_FORMULA + '); omega_0 > 0, gamma >= 0 '
               '(gamma 0 is infinite at omega_0: a run error there, a validation warning). Strengths count in eps_inf. '
               'Above a resonance Re eps may turn negative (electric_energy is then no stored energy). Read per '
               'material region at build. electric_currents_transient steps each as d2P/dt2 + gamma dP/dt + '
               'omega_0^2 P = eps0 delta_eps omega_0^2 E (gamma 0 allowed there: a lossless oscillator; a negative '
               'strength or gamma refused).',
          tip='Resonances of the material, one per line: the permittivity they add at low frequency, the angular '
              'resonance frequency and its damping (both in radians per second). Rarely needed below microwave '
              'frequencies.'),
)
_DISPERSION_PROPERTIES = (
    _dispersion_property(
        'eps_dc_loss', 'Dielectric loss (imaginary permittivity)', '1',
        'A frequency-independent dielectric loss: eps = eps_dc - j eps_dc_loss (exp(+j omega t)), loss tangent '
        'eps_dc_loss / eps_dc; unset = 0. Dissipates omega eps0 eps_dc_loss |E|^2 / 2 (q_joule, joule_loss, '
        'dielectric_loss); nothing at 0 Hz. Typical near 1 GHz: FR4 0.09 (tan delta 0.02 x 4.4), PTFE 4e-4. A loss '
        'that varies with frequency: the relaxation_* or pole properties (' + _DISPERSION_FORMULA + '). '
        'electric_currents_transient needs its setting fit_dispersion for it (a fit over a frequency band, in which '
        'the permittivity falls by 2 / pi x eps_dc_loss per e-fold of frequency).',
        'Imaginary part of the relative permittivity: how much the insulator heats per cycle. Empty means no '
        'dielectric loss.\n\nIt is the loss tangent times the static relative permittivity.', active=True),
    _dispersion_property(
        'relaxation_delta_eps', 'Relaxation strength', '1',
        'Strength delta_eps = eps_s - eps_inf of one dielectric relaxation: ' + _DISPERSION_FORMULA + '. Havriliak-'
        'Negami; alpha 0 and beta 1: Debye, beta 1: Cole-Cole, alpha 0: Cole-Davidson. eps_dc stays the STATIC value '
        'eps_s (what the DC types use), so eps_inf = eps_dc - delta_eps - the pole strengths must be > 0 (an '
        "error otherwise; electric_currents_ac runs it with model_check 'warning': Re eps < 0 at high "
        'frequency). Unset = 0: no relaxation. Setting any relaxation_* property allocates the four arrays. '
        'Pure water at 20 C about 74.6 (eps_s 80.2, eps_inf 5.6, tau 9.4e-12 s: library water_microwave).',
        'How much the relative permittivity drops across the dielectric relaxation, from its static value to its '
        'high-frequency value. Empty means none.\n\nWater: about 75, from 80 to about 6 above some tens of '
        'gigahertz.', active=True),
    _dispersion_property(
        'relaxation_tau', 'Relaxation time', 's',
        'Relaxation time of the relaxation_delta_eps term: > 0 where delta_eps is not 0 (a run error otherwise); the '
        'loss peaks near f = 1 / (2 pi tau) (Debye). Pure water at 20 C about 9.4e-12 s. An expression of heat_T '
        're-assembles the operator when the temperature changes.',
        'Time constant of the dielectric relaxation: the permittivity drops and the material absorbs most around a '
        'frequency set by it (the shorter the time, the higher the frequency).'),
    _dispersion_property(
        'relaxation_alpha', 'Relaxation broadening (Cole-Cole)', '1',
        'Cole-Cole broadening of the relaxation_delta_eps term, 0 <= alpha < 1 (1 is refused): a symmetric spread of '
        'relaxation times; unset = 0 (Debye). electric_currents_transient needs 0 or its setting fit_dispersion (a '
        'fit over a frequency band).',
        'Widens the relaxation symmetrically over more frequencies; 0 (empty) is a single relaxation time. Must stay '
        'below 1.', maximum=1.0),
    _dispersion_property(
        'relaxation_beta', 'Relaxation asymmetry (Havriliak-Negami)', '1',
        'Havriliak-Negami asymmetry of the relaxation_delta_eps term, 0 < beta <= 1: a slower fall above the loss '
        'peak; unset = 1 (Debye / Cole-Cole); alpha 0 with beta < 1 is Cole-Davidson. electric_currents_transient '
        'needs 1 or its setting fit_dispersion (a fit over a frequency band).',
        'Skews the relaxation towards high frequencies; 1 (empty) is symmetric.', maximum=1.0, min_exclusive=True),
    _dispersion_property(
        'drude_tau', 'Carrier collision time (Drude)', 's',
        'Collision time tau_D of a Drude conductor: sigma(omega) = sigma_dc / (1 + j omega tau_D) (exp(+j omega t)); '
        'from a plasma frequency omega_p and collision rate gamma: sigma_dc = eps0 omega_p^2 / gamma, drude_tau = 1 / '
        'gamma. Unset = 0: sigma_dc at every frequency. Metals ~1e-14 s (matters only far above the quasi-static '
        "range), doped semiconductors and plasmas ~1e-13 - 1e-10 s. The carriers' inertia adds an inductive Im Y; "
        'their kinetic energy is not in electric_energy (electric_currents_transient: tau dJ/dt + J = sigma_dc E, its '
        'scalar kinetic_energy).',
        'Mean time between collisions of the charge carriers: at frequencies whose period approaches this time the '
        'conductivity falls and turns inductive. Empty means the static conductivity at every frequency.'),
)
# electric_currents' piezoresistive coefficients (the same Param objects), read by solid_currents_piezoresistive
_PIEZORESISTIVE_PARAMS = tuple(param for param in _DC_MATERIAL_PROPERTIES['currents']
                               if param.name in PIEZORESISTIVE_ARRAYS)
# also electric_currents_transient's (ELECTRIC_CURRENTS_AC.material_properties: the same Param objects)
_MATERIAL_PROPERTIES = (*_dc_params('currents'), *_dc_params('electrostatics'), *_DISPERSION_PROPERTIES, *_POLE_PARAMS,
                        *_PIEZORESISTIVE_PARAMS)
# the resistivity_change slot (electric_currents_ac and _transient; their source_slots add the cadence)
PIEZORESISTIVE_SLOT_TEXT = (
    'Relative resistivity change Delta rho_ij / rho0 per element, one (6, n_elements) array in Voigt order xx, yy, '
    'zz, yz, xz, xy (tensor components): sigma_dc becomes sigma (I + Delta)^-1, a full tensor (sigma_dc must be '
    'isotropic where Delta != 0). Written by solid_currents_piezoresistive; each transfer replaces it.')


# ---- feature callbacks ----
def _boundary_entities(ctx, selection):
    """Mesh edges (triangles) or faces (tetrahedra) of a boundary selection (outer faces, object outlines)."""
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        return ctx.boundary_faces(selection.entities)
    return ctx.boundary_edges(selection.entities)


def _apply_ground(ctx, solver, feature_spec, values, selection):
    return solver.add_ground(feature_spec.name, _boundary_entities(ctx, selection))


def _ground_result(session, solver, ground, feature_spec, options):
    current = ground.current
    return {'kind': 'table', 'columns': ['feature', 'current_re', 'current_im'], 'units': ['', 'A', 'A'],
            'rows': [[ground.name, current.real, current.imag]], 'current_re': current.real,
            'current_im': current.imag}


def _apply_terminal(ctx, solver, feature_spec, values, selection):
    """A terminal of the drive; the amplitude of a voltage / current drive follows a reused sweep build (phase fixed at
    the build)."""
    drive = values['drive']
    terminal = solver.add_terminal(feature_spec.name, _boundary_entities(ctx, selection), drive, values['voltage'],
                                   values['current'], values['phase'])
    if drive in ('voltage', 'current'):   # floating / circuit terminals have no amplitude of their own
        ctx.follow_parameters(feature_spec.params, values, (drive,),
                              lambda value: solver.set_terminal_value(terminal, value, values['phase']), solver,
                              f"feature '{feature_spec.name}'")
    return terminal


def _terminal_result(session, solver, terminal, feature_spec, options):
    """One table row [feature, TERMINAL_RESULT_KEYS...] of the latest solve (whole device)."""
    result = solver.terminal_results(terminal)
    return {'kind': 'table', 'columns': ['feature', *TERMINAL_RESULT_KEYS], 'units': ['', *TERMINAL_RESULT_UNITS],
            'rows': [[terminal.name, *(result[key] for key in TERMINAL_RESULT_KEYS)]], **result}


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"probe '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    name = selection.objects[0]
    point = ctx.point_position(name) if ctx.domain.grid_kind == TETRAHEDRON_MESH else ctx.point(name)
    return solver.add_probe_at(point, values['component'])


_PROBE_UNITS = {'V_abs': 'V', 'V_phase': 'deg', 'E_abs': 'V/m', 'J_abs': 'A/m^2'}


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=_PROBE_UNITS[probe.field_component])


# ---- validation (CPU only) ----
def _unknowns(mesh, settings_values) -> int:
    """Lagrange dofs of a Triangle- / TetrahedronMeshEstimate (nodes, + edges for P2; held dofs not taken out)."""
    return int(mesh.n_nodes) + (int(mesh.n_edges) if element_order(settings_values) == 2 else 0)


def _has_reference(vctx, physics_spec) -> bool:
    """An enabled ground, voltage-driven terminal, infinite_elements (ground at infinity) or antiperiodic
    periodic_condition (no constant mode): the potential's reference."""
    if has_infinite_elements(physics_spec) or antiperiodic_cut(vctx, physics_spec):
        return True
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        params = feature.params if isinstance(feature.params, dict) else {}
        if feature.type == 'ground' or (feature.type == 'terminal' and params.get('drive', 'voltage') == 'voltage'):
            return True
    return False


def mirror_issues(vctx, physics_spec, boundary_features) -> list:
    """Model mirror planes of electric_currents_ac / _transient: a ground / terminal (boundary_features) or a
    current_density on one of the physics' own symmetry faces (error: own_mirror_face_conflicts) or on a mirror plane
    another physics makes (warning, as the DC types: mirror_face_issues)."""
    own = feature_mirror_faces(vctx.spec, physics_spec)
    path = ('physics', physics_spec.name)
    others = [face for face in mirror_faces(vctx.spec) if face not in own]
    currents = frozenset({CURRENT_DENSITY_FEATURE})
    issues = own_mirror_face_conflicts(vctx, physics_spec, boundary_features | currents, own)
    issues.extend(mirror_face_issues(vctx, physics_spec, boundary_features, path, _MIRROR_FACE_CONSEQUENCE,
                                     faces=others))
    issues.extend(mirror_face_issues(vctx, physics_spec, currents, path, MIRROR_SOURCE_CONSEQUENCE, faces=others))
    return issues


def symmetry_feature(settings, source_text='') -> FeatureType:
    """The 'symmetry' face feature of electric_currents_ac / _transient (settings: the type's settings Params, for the
    axisymmetric axis rule; source_text: the prescribed currents' sentence); no apply: create passes the
    model mirror faces to the solver (MirrorHost)."""
    def validate_symmetry(vctx, physics_spec, feature_spec, values):
        return mirror_feature_issues(vctx, physics_spec, feature_spec, settings)
    return FeatureType(
        SYMMETRY_FEATURE, 'Symmetry', 'boundary_condition', 'boundary', allow_interior=False,
        summary='Makes the selected domain edges mirror planes, so only half (or a quarter) of a structure that is '
                'the same on both sides of them needs to be drawn.',
        description=_SYMMETRY_DESCRIPTION.format(sources=source_text), validate=validate_symmetry, grids=_GRIDS)


def _validate_ac(vctx, physics_spec, settings_values):
    """Axisymmetric on tetrahedra (error), a reference (ground, voltage terminal, infinite elements or an antiperiodic
    cut; error without), boundary conflicts and mirror faces (mirror_issues), scipy, a cusolver_qr node (error), the
    host direct size limits, the materials' dispersion values (dispersion_issues), a sigma_dc / eps_dc of
    |E| (_field_law_issues), ferroelectric materials (error:
    electric_currents_transient only)."""
    path = ('physics', physics_spec.name)
    issues = []
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TETRAHEDRON_MESH and is_axisymmetric(settings_values):
        issues.append(Issue('error', path, "geometry 'axisymmetric' needs a 2D model; use 'planar' in 3D"))
    if not _has_reference(vctx, physics_spec):
        issues.append(Issue('error', path, 'no ground, voltage-driven terminal, infinite elements or antiperiodic '
                                           'condition: the potential has no reference; add a ground feature'))
    issues.extend(face_conflicts(vctx, physics_spec, _BOUNDARY_FEATURES, path))
    issues.extend(mirror_issues(vctx, physics_spec, _BOUNDARY_FEATURES))
    if not scipy_available():
        issues.append(Issue('error', path, f'{CURRENTS_AC_TYPE_NAME} assembles on the host with scipy: pip install '
                                           'scipy'))
        return issues
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {CURRENTS_AC_TYPE_NAME} factorises "
                                           'host matrices: use a host direct or cuDSS back end, or Automatic'))
    if mesh is not None and mesh.kind in _GRIDS and superlu_sized(vctx, physics_spec,
                                                                          _unknowns(mesh, settings_values)):
        unknowns = _unknowns(mesh, settings_values)
        three_d = mesh.kind == TETRAHEDRON_MESH
        limit, warn = ((SPLU_3D_LIMIT_UNKNOWNS, SPLU_3D_WARN_UNKNOWNS) if three_d
                       else (SPLU_LIMIT_UNKNOWNS, SPLU_WARN_UNKNOWNS))
        if unknowns > limit:
            issues.append(Issue('error', path, f'{unknowns:,} complex unknowns exceed the {limit:,} limit of the host '
                                               'direct solver: coarsen the mesh, use linear elements or run on the '
                                               f'gpu with cuDSS, or take {host_library_remedy()}'))
        elif unknowns > warn:
            issues.append(Issue('warning', path, f'{unknowns:,} complex unknowns: the host direct factor needs many '
                                                 'GB; consider cuDSS on the gpu backend, '
                                                 f'or {host_library_remedy()}'))
    issues.extend(dispersion_issues(vctx))
    issues.extend(_field_law_issues(vctx, physics_spec, settings_values))
    issues.extend(ferroelectric_refusal(vctx, physics_spec, CURRENTS_AC_TYPE_NAME))   # electric_currents_transient only
    return issues


def _field_law_issues(vctx, physics_spec, settings_values) -> list:
    """sigma_dc / eps_dc of the physics' own |E| (model.field_laws): a warning where the study loop has to iterate one;
    where the physics solves it: a note on the neglected harmonics, errors for an admittance matrix, for an external
    circuit at 0 Hz and over the host size limit of its real system (2 unknowns per potential)."""
    path = ('physics', physics_spec.name)
    issues, solved = [], []
    for material, law in field_laws(vctx.spec, vctx.registry, physics_spec.name):
        if law.solved:
            solved.append(material.name)
            continue
        issues.append(Issue('warning', ('material', material.name),
                            f"{law.property_name} depends on |E| of '{physics_spec.name}' and is iterated by the study "
                            f'loop from the peak field strength, because {law.reason}. That loop converges for a weak '
                            'dependence only, and harmonics are neglected'))
    if not solved:
        return issues
    names = ', '.join(solved)
    stationary = settings_values['frequency'] == 0.0
    if not stationary:
        issues.extend(Issue('info', ('material', name),
                            f"sigma_dc depends on |E| of '{physics_spec.name}': it is solved for a sinusoidal field, "
                            'with the fundamental of the current it carries (its loss per period is exact for that '
                            'field). Harmonics of the current and of the field are neglected; '
                            f'{_TRANSIENT_NAME} gives the waveforms') for name in solved)
    for feature in physics_spec.features:
        if feature.enabled and feature.type in (ADMITTANCE_MATRIX_FEATURE, LINE_PARAMETERS_FEATURE):
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f'{feature.type} needs materials that do not depend on the field (sigma_dc of '
                                f'{names} does): current and voltage are not proportional'))
        if feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE and stationary:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f'the field-dependent sigma_dc of {names} with an external circuit is not solved at 0 '
                                'Hz here: use electric_currents for the DC operating point, or a frequency > 0'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind in _GRIDS and superlu_sized(vctx, physics_spec,
                                                                          _unknowns(mesh, settings_values)):
        unknowns = _unknowns(mesh, settings_values)
        limit = SPLU_3D_LIMIT_UNKNOWNS if mesh.kind == TETRAHEDRON_MESH else SPLU_LIMIT_UNKNOWNS
        if unknowns <= limit < 2 * unknowns:   # above: the complex system's own error
            issues.append(Issue('error', path, f'the field-dependent sigma_dc of {names} needs {2 * unknowns:,} real '
                                               f'unknowns (2 per potential), over the {limit:,} limit of the host '
                                               'direct solver: coarsen the mesh, use linear elements or run on the '
                                               f'gpu with cuDSS, or take {host_library_remedy()}'))
    return issues


def _dispersion_numbers(properties, names, parameters):
    """{name: float or None (field / state dependent)} of the set ones among names."""
    return {name: plain_number(properties[name], parameters) for name in names if properties.get(name) is not None}


def _pole_rows(properties, name, parameters):
    """Rows of a pole table as lists of floats / None (an entry that is no plain number); [] when unset or not a list
    (the generic material checks report its shape)."""
    rows = properties.get(name)
    if not isinstance(rows, (list, tuple)):
        return []
    return [[plain_number(value, parameters) for value in row] for row in rows if isinstance(row, (list, tuple))]


def _material_dispersion_issues(spec, material, properties, parameters, axes, time_domain=False) -> list:
    """One selected material's dispersion values where they are plain numbers (field- / state-dependent ones are
    checked by the solver at run time): see dispersion_issues."""
    path = ('material', material.name)
    issues = []
    relaxation = _dispersion_numbers(properties, RELAXATION_ARRAYS, parameters)
    delta = relaxation.get('relaxation_delta_eps', 0.0)
    if 'relaxation_delta_eps' not in relaxation and relaxation:
        issues.append(Issue('warning', path, f"{', '.join(sorted(relaxation))} without relaxation_delta_eps has no "
                                             'effect: the relaxation strength is 0'))
    elif delta is None or delta != 0.0:
        tau = relaxation.get('relaxation_tau', 0.0)
        if tau is not None and tau <= 0.0:
            issues.append(Issue('error', path, 'relaxation_delta_eps needs relaxation_tau > 0 (the relaxation time in '
                                               's): the run would stop'))
    alpha = relaxation.get('relaxation_alpha')
    if alpha is not None and alpha >= 1.0:
        issues.append(Issue('error', path, f'relaxation_alpha must be < 1 (Cole-Cole broadening), got {alpha:g}'))
    if properties.get('drude_tau') is not None and not any(
            properties.get(name) is not None for name in ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz')):
        issues.append(Issue('warning', path, 'drude_tau without sigma_dc has no effect (the Drude conductivity is '
                                             'sigma_dc / (1 + j omega drude_tau))'))
    if time_domain:
        issues.extend(_time_domain_issues(path, properties, relaxation, delta, parameters))
    strengths = [delta]
    active = delta is not None and delta < 0.0
    for row in _pole_rows(properties, 'debye_poles', parameters):
        active = active or (row and row[0] is not None and row[0] < 0.0)
        strengths.append(row[0] if row else None)
        if len(row) == 2 and row[1] is not None and row[1] <= 0.0:
            issues.append(Issue('error', path, f'debye_poles: tau must be > 0, got {row[1]:g}'))
    for row in _pole_rows(properties, 'lorentz_poles', parameters):
        active = active or any(value is not None and value < 0.0 for value in (*row[:1], *row[2:]))
        strengths.append(row[0] if row else None)
        if len(row) == 3 and row[1] is not None and row[1] <= 0.0:
            issues.append(Issue('error', path, f'lorentz_poles: omega_0 must be > 0 rad/s, got {row[1]:g}'))
        elif len(row) == 3 and row[2] == 0.0 and not time_domain:
            issues.append(Issue('warning', path, 'lorentz_poles: an undamped resonance (gamma 0) is infinite at '
                                                 'omega_0 (a run error at that frequency); give it a damping'))
    if active and time_domain:   # electric_currents_ac: the Params' soft range
        issues.append(Issue('error', path, ACTIVE_POLE_TEXT))
    if any(value is None for value in strengths):
        return issues
    static = []
    for axis in axes:
        value = properties.get(f'eps_dc_{axis}{axis}')
        value = properties.get('eps_dc') if value is None else value
        static.append(1.0 if value is None else plain_number(value, parameters))
    if all(value is not None for value in static) and min(static) - sum(strengths) <= 0.0:
        text = (f'eps_inf = eps_dc - sum delta_eps = {min(static) - sum(strengths):g} <= 0: eps_dc is the STATIC '
                'permittivity eps_s = eps_inf + the relaxation / pole strengths (set eps_dc to the low-frequency '
                'value, not to eps_inf)')
        if time_domain:   # no override: C would be indefinite and the time stepping unstable
            issues.append(Issue('error', path, text))
        elif model_check_level(spec) == ERROR:   # overridden: the solver reports it (_admittivity)
            issues.append(refusal_issue(spec, path, text, NEGATIVE_EPS_INF_CONSEQUENCE))
    return issues


def _time_domain_issues(path, properties, relaxation, delta, parameters) -> list:
    """electric_currents_transient without its setting fit_dispersion (exact pole ODEs only;
    definition_dispersion_fit.py judges a model with it): eps_dc_loss set (error: a constant loss has no time-domain
    form), a plain relaxation_alpha != 0 or relaxation_beta != 1 with a strength (error: Cole-Cole / Havriliak-Negami
    are fractional), a relaxation_tau / drude_tau that is no plain number (warning: each distinct value is a pole group
    of its own, and a change during the run that regroups the elements stops it)."""
    issues = []
    loss = properties.get('eps_dc_loss')
    if loss is not None and plain_number(loss, parameters) != 0.0:
        issues.append(Issue('error', path, 'eps_dc_loss (a frequency-independent dielectric loss) has no time-domain '
                                           'form of its own: turn on the setting fit_dispersion of '
                                           f'{_TRANSIENT_NAME} to fit it over a frequency band (its permittivity then '
                                           'falls with frequency, as a constant loss requires), or remove it'))
    if delta is None or delta != 0.0:
        alpha, beta = relaxation.get('relaxation_alpha', 0.0), relaxation.get('relaxation_beta', 1.0)
        if (alpha is not None and alpha != 0.0) or (beta is not None and beta != 1.0):
            issues.append(Issue('error', path, 'relaxation_alpha != 0 or relaxation_beta != 1 (Cole-Cole / '
                                               'Havriliak-Negami) is a fractional relaxation without a finite pole '
                                               f'form: turn on the setting fit_dispersion of {_TRANSIENT_NAME} to '
                                               'fit it over a frequency band with Debye relaxations'))
        if properties.get('relaxation_tau') is not None and relaxation.get('relaxation_tau', 0.0) is None:
            issues.append(Issue('warning', path, _VARYING_TIME_TEXT.format(name='relaxation_tau')))
    if properties.get('drude_tau') is not None and plain_number(properties.get('drude_tau'), parameters) is None:
        issues.append(Issue('warning', path, _VARYING_TIME_TEXT.format(name='drude_tau')))
    return issues


_TRANSIENT_NAME = 'electric_currents_transient'
_VARYING_TIME_TEXT = (
    '{name} varies over the elements or with the state: in electric_currents_transient each distinct value is a pole '
    'group of its own (up to one set of element dofs per element: memory), and a change during the run that splits or '
    'merges the groups stops it')


def dispersion_issues(vctx, time_domain=False) -> list:
    """Dispersion values of every selected material (library merged) where plain numbers: relaxation_delta_eps != 0
    without relaxation_tau > 0, relaxation_alpha >= 1, a pole tau / omega_0 <= 0, eps_inf = eps_dc - sum delta_eps
    <= 0 (errors, at the material; the last one overridable in the frequency domain); relaxation_* without a strength,
    drude_tau without sigma_dc (warnings); an undamped Lorentz pole (warning, frequency domain only); time_domain
    (electric_currents_transient): _time_domain_issues."""
    axes = 'xyz' if vctx.spec.is_3d else 'xy'
    issues = []
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not material.selection:
            continue
        if any(properties.get(name) is not None for name in DISPERSION_PROPERTY_NAMES):
            issues.extend(_material_dispersion_issues(vctx.spec, material, properties, vctx.parameters, axes,
                                                      time_domain))
    return issues


def dispersion_material_names(spec) -> list:
    """Names of the selected spec materials (library merged) setting a dispersion property (the estimates book the
    evaluation)."""
    return [material.name for material, properties, _ in spec_merged_materials(spec)
            if material.selection and properties is not None
            and any(properties.get(name) is not None for name in DISPERSION_PROPERTY_NAMES)]


# ---- physics factory, estimates ----
def _create(ctx, physics_spec, values):
    """PotentialACFEMPhysics with the build's 'linear' runtime, the model mirror planes (first: every later feature
    reads them), its periodic conditions and contact layers (before the grounds / terminals: the films split the dofs)
    and the materials' pole tables."""
    from .solver_ac_fem import PotentialACFEMPhysics   # lazy: the solver imports cupy
    solver = PotentialACFEMPhysics(ctx.domain, values['frequency'], discretization=values[DISCRETIZATION_SETTING],
                                   axisymmetric=is_axisymmetric(values), thickness=values['thickness'],
                                   host_solver=ctx.solvers(physics_spec.name)['linear'])
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))
    apply_periodic_conditions(ctx, physics_spec, solver)
    apply_contact_layers(ctx, physics_spec, solver, 'ac')
    apply_pole_tables(ctx, solver)
    ctx.follow_parameters(physics_spec.settings, values, ('frequency',), solver.set_frequency, solver,
                          f"physics '{physics_spec.name}' frequency")
    return solver


def apply_pole_tables(ctx, solver) -> None:
    """add_dispersion_poles (solver_ac_fem.DispersionHost: the AC and transient solvers) per material region setting
    debye_poles / lorentz_poles (rows resolved over the parameters; the per-element dispersion arrays need nothing
    here: the solver reads them per assembly)."""
    for region in ctx.material_regions:
        rows = {}
        for param in _POLE_PARAMS:
            raw = region.properties.get(param.name)
            rows[param.name] = () if raw is None else resolve_values((param,), {param.name: raw},
                                                                      ctx.parameters)[param.name]
        if any(rows.values()):
            solver.add_dispersion_poles(region.mask, rows['debye_poles'], rows['lorentz_poles'], region.name)


_CSR_COPIES = 6        # complex host CSR copies: operator, P, P^T, the product's intermediate, the solved matrix, slack
# field laws solved here (field_law_ac): Newton iterations per solve (uncalibrated: a cold start; warm ones take fewer),
# float64 passes per law element over its local x local blocks and over per-element values (the law at every point of
# the quarter period, some 15 times per iteration), numpy calls
_LAW_ITERATIONS_GUESS = 12.0
_LAW_BLOCK_PASSES = 24
_LAW_EVALUATION_PASSES = 2000
_LAW_NUMPY_CALLS = 4000
_POINT_VALUES = 8      # complex128 rule-point values per element of one post-processing chunk (V, grad V, weights)


def _memory_estimate(settings_values, mesh, context):
    """Host: the complex CSR copies of one assembly and reduction, the factor (SuperLU at its counted fill;
    MUMPS / PARDISO scaled; cuDSS: harmonic_direct.cudss_ldlt_items, its refactor items keyed to this type's
    operator properties), V and its reactions, the element results and materials, one post-processing chunk, the
    admittance_matrix columns (definition_matrices.admittance_memory_items: host block, cuDSS block solve as its own
    phase), the periodic_condition ties, the dielectric dispersion evaluation of an assembly (dispersion_items; the
    infinite_elements feature books its own items), a piezoresistive target's full admittivity tensor (the extra
    off-diagonal complex128 entries per element, kept with the host) plus definition.piezoresistive_memory; device:
    the float32 element state (uncalibrated)."""
    from .solver_ac_fem import POST_CHUNK   # lazy: the solver imports cupy
    three_d = mesh.kind == TETRAHEDRON_MESH
    dofs = _unknowns(mesh, settings_values)
    elements = int(mesh.n_elements)
    order = element_order(settings_values)
    entries = int(round(lagrange_entries_per_dof(mesh, order) * dofs))
    n_fields = len(element_field_names(3 if three_d else 2))
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (complex128, FEM counted fill)',
                                          mesh_factor_entries(mesh, order, dofs,
                                                              periodic=closed_axes(context.physics_spec,
                                                                                   3 if three_d else 2)), dofs, entries)
    local = (4 if order == 1 else 10) if three_d else (3 if order == 1 else 6)
    built_items = (('host matrices (complex128 CSR copies)', _CSR_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries),
                   ('element blocks of the assembly (complex128)', COMPLEX128_BYTES * local * local * elements),
                   ('dof maps, V, reactions and held values (host)', INT64_BYTES * local * elements
                    + 4 * COMPLEX128_BYTES * dofs),
                   ('element results and materials (host float64 / complex128)',
                    (n_fields + 6) * FLOAT64_BYTES * elements + 3 * COMPLEX128_BYTES * elements))
    shown_item = ('rule-point values of one post-processing chunk (complex128)',
                  _POINT_VALUES * 15 * COMPLEX128_BYTES * min(elements, POST_CHUNK))
    cudss = cudss_ldlt_estimate_items(context, dofs, entries, _OPERATOR_PROPERTY_NAMES)
    matrix_host, matrix_transient = admittance_memory_items(context, dofs, dofs,
                                                            matrix_column_count(context.physics_spec))
    cudss['transient_items'] = [*cudss['transient_items'], *matrix_transient]
    periodic = len(enabled_periodic(context.physics_spec))
    tie_items = ((f'periodic ties ({periodic} conditions: pair ids, root maps; host int64)',
                  4 * INT64_BYTES * dofs),) if periodic else ()
    dimensions = 3 if three_d else 2
    dispersion = dispersion_items(context.spec, elements, dimensions)
    strained = piezoresistive_coupled(context)
    tensor_items = ((f'piezoresistive admittivity tensor (complex128, {dimensions} x {dimensions} per element; the '
                     'diagonal is counted above)', (dimensions - 1) * dimensions * COMPLEX128_BYTES * elements),
                    ) if strained else ()
    estimate = MemoryEstimate.from_items(
        ((f'element fields ({n_fields} x float32)', n_fields * FLOAT32_BYTES * elements),),
        host_items=(factor_items + built_items + (shown_item,) + tie_items + matrix_host + dispersion + tensor_items),
        **cudss)
    parts = [estimate]
    if strained:
        parts.append(piezoresistive_memory(mesh))
    lines = line_memory(context.physics_spec, mesh, order, dofs, entries)
    if lines is not None:
        parts.append(lines)
    law_item = field_law_memory_item(context, mesh, order)
    if law_item is not None:
        parts.extend((law_item, _field_law_memory(context, mesh, order, dofs, entries, dimensions)))
    return combine(parts) if len(parts) > 1 else estimate


def _field_law_memory(context, mesh, order, dofs, entries, dimensions) -> MemoryEstimate:
    """The real system of a solved field law (2 unknowns per potential, 4 entries per complex one) and its LU, alive
    beside the complex factor."""
    size, stored = 2 * dofs, 4 * entries
    label = 'field-dependent material: SuperLU L + U of its real system (float64, counted fill)'
    factor = host_ldlt_factor_items(context, label, mesh_factor_entries(mesh, order, size, 2,
                                                                        periodic=closed_axes(context.physics_spec,
                                                                                             dimensions)), size, stored,
                                    value_bytes=FLOAT64_BYTES, symmetric=False)
    matrices = ('field-dependent material: its real operator (float64 blocks and CSR) and law matrices',
                (2 * FLOAT64_CSR_ENTRY_BYTES + FLOAT64_BYTES) * stored + 6 * COMPLEX128_CSR_ENTRY_BYTES * entries)
    return MemoryEstimate.from_items((), host_items=(*factor, matrices), **cudss_ldlt_estimate_items(
        context, size, stored, _OPERATOR_PROPERTY_NAMES, value_bytes=FLOAT64_BYTES, dimensions=dimensions,
        symmetric=False))


def dispersion_items(spec, elements, d) -> tuple:
    """Host items of PotentialACFEMPhysics._admittivity / _dispersion when a selected material sets a dispersion
    property: float64 host copies of the dispersion arrays (at most all of them), the strength, the complex shift and
    Drude factor, the complex permittivity and the kept dielectric loss per axis, and one bool element mask per
    material with pole tables (the optional MaterialGrid arrays themselves belong to the materials)."""
    names = dispersion_material_names(spec)
    if not names:
        return ()
    per_element = ((len(DISPERSION_ARRAYS) + 1) * FLOAT64_BYTES + 2 * COMPLEX128_BYTES
                   + d * (COMPLEX128_BYTES + FLOAT64_BYTES))
    pole_regions = sum(1 for material, properties, _ in spec_merged_materials(spec)
                       if material.name in names and any(properties.get(name) is not None
                                                         for name in POLE_TABLE_PROPERTIES))
    return ((f'dielectric dispersion of one assembly ({len(names)} materials: parameters, eps(omega), dielectric loss; '
             'host float64 / complex128)', per_element * elements + pole_regions * elements),)


def _time_estimate(settings_values, mesh, context):
    """The 'linear' factor and solves of the complex Lagrange system (one factorisation; an operator following a state
    refactorises on cuDSS, else recycles by GMRES: counted as a factorisation here), plus one solve per terminal of an
    admittance_matrix result (one block solve on the kept factor, counted as separate solves); a solved field law adds
    a guessed _LAW_ITERATIONS_GUESS real LU factorisations of twice the size per solve; assembly (once per
    frequency: the dielectric dispersion makes the operator frequency dependent per element, O(elements x terms)),
    post-processing and the matrix's reaction products are not estimated."""
    order = element_order(settings_values)
    unknowns = float(_unknowns(mesh, settings_values))
    # a piezoresistive target and a moving mesh re-assemble and refactorise per transfer, like an operator following a
    # state
    rebuilds = (rebuilt_by_state(context, _OPERATOR_PROPERTY_NAMES) or piezoresistive_coupled(context)
                or moving_mesh_target(context))
    driven = coupling_target(context) or rebuilds
    solves, kind, _ = context.static_solves() if driven else (1.0, 'exact', None)
    columns = matrix_column_count(context.physics_spec)   # admittance_matrix: on the kept factor, no refactor
    on_cudss = linear_solver_cudss(context.solvers)
    host = {} if on_cudss else {'backend': 'cpu'}
    linear = context.solver_work('linear', unknowns=unknowns, nnz=lagrange_entries_per_dof(mesh, order) * unknowns,
                                 value_bytes=16, dimensions=3 if mesh.kind == TETRAHEDRON_MESH else 2,
                                 solves=solves + columns, solves_kind=kind, per_step=False,
                                 factorizations=solves if rebuilds else 1.0,
                                 factorizations_kind=kind if rebuilds else 'exact', factorizations_per_step=False,
                                 **host)
    parts = [linear]
    lines = line_time(context, unknowns, lagrange_entries_per_dof(mesh, order) * unknowns)
    if lines is not None:
        parts.append(lines)
    law_names = list(dict.fromkeys(material.name for material, law in field_laws(
        context.spec, context.registry, context.physics_spec.name) if law.solved))
    if law_names:
        three_d = mesh.kind == TETRAHEDRON_MESH
        local = (4 if order == 1 else 10) if three_d else (3 if order == 1 else 6)
        entries = lagrange_entries_per_dof(mesh, order) * unknowns
        newton = _LAW_ITERATIONS_GUESS * solves
        parts.append(te.TimeEstimate((te.TimeItem(
            'field-dependent material: Newton assembly and law evaluations', 'iteration', newton, 'guess',
            (te.HostStream(FLOAT64_BYTES * painted_fraction(mesh, law_names) * float(mesh.n_elements)
                           * (_LAW_BLOCK_PASSES * local * local + _LAW_EVALUATION_PASSES)
                           + 12 * COMPLEX128_CSR_ENTRY_BYTES * entries),
             numpy_calls(_LAW_NUMPY_CALLS))),)))
        parts.append(context.solver_work('linear', unknowns=2.0 * unknowns, nnz=4.0 * entries,
                                         value_bytes=FLOAT64_BYTES, dimensions=3 if three_d else 2, solves=newton,
                                         solves_kind='guess', per_step=False, factorizations=newton,
                                         factorizations_kind='guess', factorizations_per_step=False, **host))
    return te.combine((te.TimeEstimate(not_estimated=('Lagrange assembly (with the dielectric dispersion, per '
                                                      'frequency), reduction and post-processing (and the '
                                                      'admittance-matrix reactions)',)), *parts))


def _scalar_outputs(settings_values, physics_spec):
    """joule_loss, dielectric_loss, electric_energy, <terminal>_<key> per enabled terminal, <ground>_current_re / _im
    per ground, <source>_<key> per enabled current_density / current_source, <layer>_<key> per enabled contact_layer,
    <shell>_<key> per enabled current_shell, exterior_current_re / _im with infinite_elements."""
    names = ['joule_loss', 'dielectric_loss', 'electric_energy']
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'terminal':
            names.extend(f'{feature.name}_{key}' for key in TERMINAL_RESULT_KEYS)
        elif feature.enabled and feature.type == 'ground':
            names.extend((f'{feature.name}_current_re', f'{feature.name}_current_im'))
    names.extend(current_scalar_names(physics_spec, 'ac'))
    names.extend(contact_layer_scalar_names(physics_spec, 'ac'))
    names.extend(current_shell_scalar_names(physics_spec, 'ac'))
    if has_infinite_elements(physics_spec):
        names.extend(EXTERIOR_CURRENT_KEYS)
    return tuple(names)


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
    cells = 'tetrahedra' if mesh_kind == TETRAHEDRON_MESH else 'triangles'
    return (f'Finite elements on {cells} ({order}) for the complex electric potential, solved directly once per '
            'frequency (several times where the conductivity depends on the field strength).'
            + open_boundary_solve_text(physics_spec), [])


# ---- texts ----
_GROUND_DESCRIPTION = (
    'V = 0 on the selected boundaries (outer faces or object outlines / interfaces). Result: the current into the '
    'domain there (re, im) [A, whole device], also scalars <feature>_current_re / _im.')
_TERMINAL_DESCRIPTION = (
    'An electrode on the selected boundaries. drive voltage: V = voltage e^(j phase) held on every node; drive '
    'current: the boundary is one floating equipotential carrying I = current e^(j phase) into the domain; drive '
    'floating: an isolated equipotential with net current 0 whose potential is solved (reported as its voltage; '
    'current ~0, impedance NaN); drive circuit: an external_circuit feature of this physics sets its current. Grounds '
    'and terminals must not touch (a shared mesh node is a build error). Result \'table\': one row [feature, '
    + ', '.join(TERMINAL_RESULT_KEYS) + '] (also scalars <feature>_<key>): V and I (> 0 into the domain) as '
    'phasors, Z = V / I, power Re(V I*) / 2; whole device (2D planar x thickness, axisymmetric whole ring; reaching '
    'a symmetry plane: the unfolded terminal, its image in parallel, x 2 per plane, the current drive value too). '
    'Z holds the effect of every other drive and prescribed current acting at once: the '
    'terminals\' own impedances are admittance_matrix.')
_SYMMETRY_DESCRIPTION = (
    'Even mirror plane on outer faces (x_lo ... z_hi): the face stays insulated (n . J = 0, as a face without a '
    'feature, so the solve is unchanged) and becomes a model mirror plane (core.mirror): fields unfold V even across '
    'it (the normal E / J components odd, the tangential ones even; Unfold mirror planes, '
    'Results.field(unfold=True)), field derived values reaching it add the image, and the results are those of the '
    'unfolded device: a ground / terminal with a node on the plane joins its image in parallel, x 2 per such plane '
    '(its currents in the table, scalars and series, its admittance_matrix row; a current drive and an external '
    "circuit's current are the unfolded terminal's; a terminal off the plane keeps its own value, its image is "
    'another terminal, and mixed factors make the admittance matrix nonsymmetric: no subcircuit), the window totals '
    '(losses, energies, the current to infinity) x 2 per plane, contact layers and current shells reaching it x 2 '
    'per plane{sources}. Errors: a ground, terminal or current_density on the same face, a circuit terminal that '
    'misses a mirror plane (its image there is an electrode the netlist cannot connect), a current shell lying in the '
    'plane, a periodic_condition on it or a rotational sector beside it, the x_lo axis and x_hi cylinder of geometry '
    'axisymmetric, polar / spherical domains, another physics with mirror bc settings (EM) that does not set the '
    'face symmetric / antisymmetric, parity_sectors (no odd potential mirror feature).')
MIRRORED_SOURCES = ', current densities and current sources reaching it x 2 per plane'   # also the transient's
_PROBE_DESCRIPTION = ('|V|, arg V [deg], |E| or |J| (J = (sigma(omega) + j omega eps0 eps(omega)) E) at the point, '
                      'one sample per solve plus one at the end of the run.')
_SCALARS_HELP = (
    'joule_loss [W]: all the dissipation, time-averaged int Re(Y) |E|^2 / 2 = conduction (Re sigma(omega): sigma_dc, '
    'Drude) + dielectric loss; dielectric_loss [W]: its dielectric part int omega eps0 (-Im eps(omega)) |E|^2 / 2 '
    '(eps_dc_loss, relaxations, poles; 0 at 0 Hz and without them); electric_energy [J]: time-averaged int eps0 Re '
    'eps(omega) |E|^2 / 4 (the stored energy of a non-dispersive medium; with dispersion the field energy at Re eps, '
    'not the Brillouin energy of the polarisation; Drude kinetic energy excluded); per enabled terminal <terminal>_'
    + ', <terminal>_'.join(TERMINAL_RESULT_KEYS) + '; per ground '
    '<ground>_current_re / _im; with infinite_elements exterior_current_re / _im [A]: the current to infinity '
    '(out of the window through the layer, > 0 out). Whole device: 2D planar x thickness, axisymmetric whole rings, '
    'symmetry planes unfolded (totals x 2 per plane, a terminal / ground x 2 per plane it reaches). The terminal '
    '(and prescribed current) powers sum to joule_loss (contact layers included; with symmetry planes when every '
    'terminal reaches every plane: an image off a plane is another terminal of the unfolded device, not reported).')
_PHYSICS_DESCRIPTION = (
    'Frequency-domain electric currents: -div((sigma(omega) + j omega eps0 eps(omega)) grad V) = 0 with phasors '
    'exp(+j omega t) of peak amplitude, conduction and displacement currents in every material (insulators carry '
    'displacement current only), diagonal tensors per axis (no xy cross terms; sigma a full tensor where '
    'solid_currents_piezoresistive strains it: a static strain under the small signal). sigma_dc / eps_dc are the '
    'static '
    'values; dielectric dispersion (isotropic, added to every axis) by material properties: ' + _DISPERSION_FORMULA
    + ', sigma(omega) = sigma_dc / (1 + j omega drude_tau) (constant loss, Debye / Cole-Cole / Havriliak-Negami '
    'relaxation, multi-pole Debye, Lorentz resonances, Drude carriers; the operator is re-assembled per frequency). '
    'Lagrange elements (setting discretization) on '
    'triangles (2D planar with an out-of-plane thickness, or axisymmetric) or straight tetrahedra (3D); boundaries '
    'without a feature are insulating (n . J = 0). Grounds hold V = 0; terminals are voltage-driven, current-driven '
    'or unconnected (floating) equipotentials or driven by an external circuit; current_density prescribes the normal '
    'current density of a boundary, current_source a current per volume; admittance_matrix gives the '
    'terminals\' conductance / capacitance (and impedance) matrices and a SPICE subcircuit. Needs a ground or a '
    'voltage terminal (or infinite_elements: open space grounded at infinity; or an antiperiodic periodic_condition); '
    'periodic_condition ties periodic / antiperiodic / sector cuts. Fields are element means; V is nodal in the '
    'display. One complex symmetric LDL^T per operator through the linear solver (Automatic: double cuDSS on the gpu '
    'backend with nvmath-python, else host SuperLU); a material change recycles the old factor by GMRES. A sigma_dc of '
    'the own |E| (<physics>_E_abs, the peak amplitude) is solved here for a sinusoidal field: sigma(omega) becomes the '
    'describing function (4 / pi) int_0^(pi/2) sigma_dc(|E| sin t) sin^2 t dt per element (exact loss per period of '
    'that field, harmonics neglected; also what the sigma_dc fields then show; 0 Hz: sigma_dc(|E|)), by a Newton '
    'iteration with one real LU of twice the size each. On a moving mesh (moving_mesh_deformation) it solves the small '
    'signal on the deformed geometry, at rest over a period: the motional current of a bias voltage (V dC/dt at the '
    'mechanical frequency, a condenser microphone) is not part of it. Symmetry faces (and mirror planes of other '
    'physics) unfold the results to the whole device.')
_PHYSICS_SUMMARY = ('Alternating currents in conductors and lossy dielectrics: impedances, admittances, Joule and '
                    'dielectric losses and displacement currents in 2D and 3D, with frequency-dependent materials.')


# ---- type ----
_FEATURES = (
    FeatureType('ground', 'Ground', 'boundary_condition', 'boundary', result_kind='table',
                summary='Holds the selected boundaries at 0 V and reports the current through them.',
                surface_kinds=SURFACE_KINDS, description=_GROUND_DESCRIPTION + SURFACE_TEXT,
                apply=_apply_ground, result=_ground_result, grids=_GRIDS),
    FeatureType('terminal', 'Terminal', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('drive', 'choice', 'voltage', label='Drive', choices=TERMINAL_DRIVES,
                              choice_labels=(('voltage', 'Voltage'), ('current', 'Current'),
                                             ('floating', 'Floating (no connection)'),
                                             ('circuit', 'External circuit')),
                              help="'voltage' holds the voltage; 'current' injects the current into a floating "
                                   "equipotential; 'floating': an isolated equipotential electrode with net current "
                                   '0 (a floating plate, shield or sensing electrode): its potential is solved and '
                                   'reported as its voltage (its current is the solve residual, its impedance NaN; '
                                   'not a reference: the physics still needs a ground or a voltage terminal); '
                                   "'circuit': an external_circuit feature naming this terminal.",
                              tip='How the terminal is driven. Floating: an isolated conductor that takes whatever '
                                  'voltage the field gives it.'),
                        Param('voltage', 'float', 1.0, label='Voltage amplitude', unit='V', follows_parameters=True,
                              visible_if=(('drive', ('voltage',)),), help='Peak, against ground.',
                              tip='Peak value of the alternating voltage.'),
                        Param('current', 'float', 1e-3, label='Current amplitude', unit='A', follows_parameters=True,
                              visible_if=(('drive', ('current',)),),
                              help='Peak, into the domain; whole device (2D planar x thickness, axisymmetric ring).',
                              tip='Peak value of the alternating current fed in.'),
                        Param('phase', 'float', 0.0, label='Phase', unit='deg',
                              visible_if=(('drive', ('voltage', 'current')),), help='Of the voltage / current phasor.',
                              tip='Phase shift in degrees.')),
                summary='An electrode driven by a voltage, a current or an external circuit; reports its voltage, '
                        'current, impedance and power.',
                surface_kinds=SURFACE_KINDS, description=_TERMINAL_DESCRIPTION + SURFACE_TEXT,
                apply=_apply_terminal, result=_terminal_result,
                validate=validate_circuit_drive, grids=_GRIDS),
    current_density_feature('ac'),   # prescribed normal current density (definition_boundary_currents)
    ac_current_source_feature(),
    FeatureType('probe', 'Potential probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'V_abs', label='Quantity', choices=PROBE_COMPONENTS,
                              choice_labels=(('V_abs', 'Potential amplitude'), ('V_phase', 'Potential phase'),
                                             ('E_abs', 'Electric field amplitude'),
                                             ('J_abs', 'Current density amplitude')),
                              help='Evaluated at the point.', tip='Quantity recorded at the point.'),),
                result_kind='timeseries',
                summary='Records the potential, field or current density at a point after every solve.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=_GRIDS),
    external_circuit_feature(('terminal',), _GRIDS, analyses=frequency_analyses),
    AC_FORCE_FEATURE,
    AC_BREAKDOWN_FEATURE,   # breakdown_integral at the worst phase (breakdown_time.py)
    admittance_matrix_feature(_GRIDS),
    LINE_PARAMETERS_FEATURE_TYPE,   # R, L, G, C per length over frequency (definition_line_parameters)
    infinite_elements_feature('ac'),   # open space, ground at infinity (open_boundaries.py)
    periodic_feature('ac'),   # periodic / antiperiodic / sector ties (open_boundaries.py)
    contact_layer_feature('ac'),   # thin films / contact resistances (definition_contact_layers)
    current_shell_feature('ac'),   # thin conducting / dielectric shells (definition_shells)
    symmetry_feature(_SETTINGS, MIRRORED_SOURCES),   # model mirror planes (solver_ac_fem.MirrorHost)
)

ELECTRIC_CURRENTS_AC = PhysicsType(
    name=CURRENTS_AC_TYPE_NAME,
    label='Electric Currents, AC',
    default_instance_name='currents_ac',
    family='',
    group='electrical',
    dimensions=(2, 3),
    spaces_2d=('planar', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    description=_PHYSICS_DESCRIPTION,
    summary=_PHYSICS_SUMMARY,
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    unset_values=CURRENTS_AC_UNSET_VALUES,
    material_schema=dict(CURRENTS_AC_SCHEMA),
    # dispersion arrays, when a material sets one; the piezoresistive coefficients, allocated by
    # solid_currents_piezoresistive (target_material_arrays)
    optional_material_schema={**OPTIONAL_DISPERSION_SCHEMA, **OPTIONAL_PIEZORESISTIVE_SCHEMA},
    source_slots={RESISTIVITY_CHANGE_SLOT: ('1', PIEZORESISTIVE_SLOT_TEXT + ' The operator is re-assembled and '
                                                 'refactorised at the next solve.')},
    state_fields=tuple(CURRENTS_AC_FIELD_INFOS.values()),
    output_fields=tuple({**CURRENTS_AC_FIELD_INFOS, **CURRENTS_AC_3D_FIELD_INFOS}.values()),
    supported_studies=(STATIONARY_STUDY,),
    default_study={'type': STATIONARY_STUDY},
    uses_dispersion=False,
    create=_create,
    validate=_validate_ac,
    memory_estimate=_memory_estimate,
    time_estimate=with_ac_breakdown_time(_time_estimate),
    # the film split and matrices (definition_contact_layers), the shell matrices (definition_shells)
    build_time_estimate=with_shell_build_time(contact_layer_build_time),
    scalar_outputs=with_force_scalars(with_ac_breakdown_scalars(_scalar_outputs)),
    scalar_outputs_dimensions=True,   # force scalars: planar 2D lists force_x / _y, torque_z only
    scalar_outputs_help=(_SCALARS_HELP + CURRENT_SCALARS_HELP['ac'] + FILM_SCALARS_HELP['ac'] + SHELL_SCALARS_HELP['ac']
                         + force_scalars_help(None, ' Time averages; 2D planar here the whole device (x thickness: N, '
                                                    'N m), not per unit depth.')
                         + AC_BREAKDOWN_SCALARS_HELP),
    solver_roles={'linear': CURRENTS_AC_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled complex system; the float32 element state on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
    mesh_periodic_axes=periodic_mesh_axes,   # periodic_condition: matched opposite window sides
)


def _selftest_cases():
    """The electric_currents_ac SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_ac import CURRENTS_AC_SELFTEST_CASES
    from .selftests_boundary_currents import BOUNDARY_CURRENT_AC_SELFTEST_CASES
    from .selftests_breakdown_time import BREAKDOWN_AC_SELFTEST_CASES
    from .selftests_contact_layers import CONTACT_LAYER_AC_SELFTEST_CASES
    from .selftests_field_law_ac import FIELD_LAW_AC_SELFTEST_CASES
    from .selftests_line_parameters import LINE_PARAMETERS_SELFTEST_CASES
    from .selftests_open_boundaries import OPEN_BOUNDARY_AC_SELFTEST_CASES
    from .selftests_outer_contact_layers import OUTER_CONTACT_LAYER_AC_SELFTEST_CASES
    from .selftests_shells import CURRENT_SHELL_AC_SELFTEST_CASES
    return (CURRENTS_AC_SELFTEST_CASES + OPEN_BOUNDARY_AC_SELFTEST_CASES + CONTACT_LAYER_AC_SELFTEST_CASES
            + CURRENT_SHELL_AC_SELFTEST_CASES + BOUNDARY_CURRENT_AC_SELFTEST_CASES
            + FIELD_LAW_AC_SELFTEST_CASES + BREAKDOWN_AC_SELFTEST_CASES
            + OUTER_CONTACT_LAYER_AC_SELFTEST_CASES + LINE_PARAMETERS_SELFTEST_CASES)


def register(registry):
    """The electric_currents_ac type, then its selftest loader."""
    registry.register_physics(ELECTRIC_CURRENTS_AC)
    registry.register_selftests(_selftest_cases)
