"""Model definition of 'em_eme' (2D eigenmode expansion along x or y: settings, 'modes' material vocabulary, port /
section-table / length-sweep / periodic / bend features, validation, memory estimate) with its self-tests and
templates; register also registers the 3D type em_eme_3d (definition3d imports the shared feature pieces from here)."""
import math
from dataclasses import replace

from ...core import time_estimate as te
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate
from ...core.design_density import DESIGN_FEATURE_TYPES
from ...core.solve_method import HeldObject
from ...model.definition_helpers import EXPORT_CLASH_NOTE, optimization_evaluations, spec_merged_materials
from ...model.schema import (OPTIMIZATION_STUDY, STATIONARY_STUDY, FeatureType, Issue, Param, PhysicsType,
                             feature_path, known_physics, refusal_issue)
from ...solvers.arpack_shift_invert import APPLICATIONS_PER_BASIS_GUESS, arnoldi_basis_size
from ..em.definition_common import (CPML_BC_HELP, DEFAULT_WAVELENGTH, EM_FAMILY, FREQUENCY_DOMAIN_STUDY,
                                    PERIODIC_BC_HELP, all_solved_wavelengths, apply_pec, boundary_settings_params,
                                    em_material_params, em_unset_values, first_solved_wavelength,
                                    make_validate_physics, object_result,
                                    quasi_static_domain_requirements, shortest_solved_wavelength, source_slot_docs,
                                    unused_wavelength_issues, write_dispersive_materials)
from ..em.definition_design import design_region_feature
from ..em.definition_sparameters import EXPORT_PARAMS, SPARAMETERS
from ..em.memory_estimates import pec_memory_estimate
from ..em.materials import EM_MATERIAL_SCHEMAS
from ..em.mode_methods import study_wavelengths
from ..em.slab_modes import DENSE_COMPLEX_MAX_CELLS
from .adjoint import EME_OBJECTIVE_QUANTITIES, objective_result
from .eme_solve_methods import (ADJOINT_GRADIENTS_ITEM, EME_SOLVES_ITEM, FIELD_RESOLVES_ITEM, INTERFACES_ITEM,
                                LENGTH_SWEEP_ITEM, LENGTH_SWEEP_LINKS_ITEM, PERIODIC_LINK_ITEM, SECTION_CASCADE_ITEM,
                                SECTION_MODES_ITEM, eme_method)
from .renderer import EME_FIELD_INFOS
from .selftests import EME_TEMPLATES
from .solver import (LENGTH_SWEEP_LIVE_BLOCKS, MODE_CACHE_BYTES, EME_PERMITTIVITY_ARRAYS, EME_PERMITTIVITY_SLOTS,
                     EMEPhysics, length_sweep_chunk, length_sweep_result, periodic_result, ports_monitor,
                     ports_result, ports_sparameters, section_table_result)

TYPE_NAME = 'em_eme'
PORTS_FEATURE = 'eme_ports'
_DEFAULT_PORT_MODES = 4
_DEFAULT_STRETCH_FACTORS = (0.5, 1.0, 1.5, 2.0)   # eme_length_sweep default (estimates of an unset value)
_DEFAULT_PERIODS = 10                            # eme_periodic n_periods default (likewise)

# ---- settings (help texts shared with definition3d) ----
TRUNCATED_BASIS_HELP = ('A truncated basis leaves a projection error, reported as the section table reciprocity_defect '
                        '(run-log warning above 1e-3): raise n_modes until the port results converge.')
COMPLEX_EPS_HELP = 'The mode solves use eps - j sigma_e / (omega eps0) + every Drude / Lorentz pole chi(omega).'
_BC_HELP = ' '.join((
    'The faces along propagation_axis are the ports: the end cell layers continue to infinity and their bc is not '
    'read (pec / pmc avoid the unused cpml padding; periodic and mirrors are refused). The transverse faces bound '
    'every section line as in em_fdfd_*:',
    CPML_BC_HELP,
    'The mode solves keep the PML modes as radiation (unlike em_modes and mode ports), so radiating structures '
    'converge more slowly in n_modes.',
    PERIODIC_BC_HELP,
    'pec, pmc and mirrors pin the outermost cell as the em_fdfd_* walls do.',
))
_SETTINGS = (
    Param('polarization', 'choice', 'ez', label='Polarisation', choices=('ez', 'hz'),
          choice_labels=(('ez', 'Electric field out of the plane'), ('hz', 'Magnetic field out of the plane')),
          help='ez: E_z, H_x, H_y, reads eps_r (= eps_zz); hz: H_z, E_x, E_y, reads eps_xx / eps_yy. Lines and '
               'interfaces as em_fdfd_ez / em_fdfd_hz.',
          tip='Which field points out of the drawing: the electric field (light polarised out of the plane) or the '
              'magnetic field (light polarised in the plane).'),
    Param('propagation_axis', 'choice', 'x', label='Propagation axis', choices=('x', 'y'),
          choice_labels=(('x', 'Along x'), ('y', 'Along y')),
          help='Axis along which the device is cut: each cell layer normal to it is a slice, consecutive equal '
               'slices form a section (a taper is a staircase at the mesh resolution: refine there); its lo / hi '
               'faces are the ports.',
          tip='Direction in which the light travels through the device; its two edges are the input and output.'),
    Param('wavelength', 'float', DEFAULT_WAVELENGTH, label='Wavelength', unit='m', min=0.0, min_exclusive=True,
          follows_parameters=True,
          help='Vacuum wavelength of a stationary solve; a frequency_domain study solves its own wavelengths '
               'instead. Materials enter at omega (sigma_e and poles complex). Line modes need >= 10 cells per '
               'lambda0 / |n| along the line (validated at the build value only). A sweep with reuse_build follows '
               'it without rebuilding (not on an auto mesh sized by it). Typical 1.31e-6 or 1.55e-6 m.',
          tip='Vacuum wavelength of the light in metres: 1.55e-6 for 1550 nm. A frequency domain study uses its own '
              'list instead.'),
    Param('n_modes', 'int', 20, label='Modes per section', min=0,
          help='Modes per section line (descending Re(k_t^2), evanescent last, PML modes kept). 0 = every active '
               'line cell, a complete basis: mode matching exact for the discretised line (reciprocal S; lossless: '
               'power conserved), O(m^3) per section for m line cells. ' + TRUNCATED_BASIS_HELP + ' 10-40 typical, '
               'more with cpml line faces.',
          tip='How many modes describe the light in each slice of the device. More modes are more accurate and '
              'slower; 0 uses all of them.'),
    Param('section_tolerance', 'float', 0.0, label='Section tolerance', unit='1', min=0.0,
          help="Slices whose material rows (permittivity, sigma_e, mu_r, sigma_m, pole regions, PEC) differ from the "
               "section's first slice by at most this fraction of each row's max |value| join it (solved on that "
               'slice); 0 = identical slices only. > 0 merges smoothly varying (e.g. heated) regions into a material '
               'staircase. An optimization study refuses > 0 (model_check overrides: approximate gradient).',
          tip='How different two neighbouring slices may be and still count as one section. Keep 0 unless the '
              'material varies smoothly, e.g. after heating.'),
) + boundary_settings_params(_BC_HELP)

# ---- material vocabulary (the em_modes rows: all three permittivity arrays exist) ----
SIGMA_M_HELP = 'Magnetic loss: mu_r gains -j sigma_m / (omega mu0) (artificial absorbers only).'
_MATERIAL_PROPERTIES = em_material_params('modes', {
    'eps_r': ('Isotropic: sets eps_zz (ez) and eps_xx, eps_yy (hz) unless the material sets those. '
              f'{COMPLEX_EPS_HELP} Dispersive material: the background eps_inf.'),
    'eps_zz': 'The only component E_z sees (polarization ez); overrides eps_r for E_z.',
    'sigma_e': f'Ohmic loss on every E component. {COMPLEX_EPS_HELP}',
    'mu_r': 'Real relative permeability, 1 for practically every optical material.',
    'sigma_m': SIGMA_M_HELP,
}, tips={'eps_zz': ('Permittivity for the electric field along z, out of the plane, used with the electric field out '
                    "of the plane. When set it replaces 'Relative permittivity' for that direction.")})

# ---- features ----
_PORTS_PARAMS = (
    Param('input_face', 'choice', 'lo', label='Input face', choices=('lo', 'hi'),
          choice_labels=(('lo', 'Low end (x_lo or y_lo)'), ('hi', 'High end (x_hi or y_hi)')),
          help='Port face of the incident mode: lo = x_lo / y_lo of propagation_axis (incident toward +axis), hi the '
               'opposite.',
          tip='Edge of the device where the light comes in.'),
    Param('input_mode', 'int', 1, label='Input mode', min=1,
          help='Rank of the incident mode among the input face port modes (mode solver ranking: 1 = largest Re '
               'n_eff, PML modes of a cpml face last, so mode k is the k-th mode mode ports would find). It must '
               'propagate, else the power fractions are NaN with a run-log warning.',
          tip='Which mode of the input waveguide comes in: 1 is the fundamental mode.'),
    Param('input_power', 'float', 1.0, label='Input power', unit='W/m', min=0.0, min_exclusive=True,
          help='Incident mode power per unit length in z; scales only the reconstructed fields, not the S-matrix or '
               'power fractions.',
          tip='Power of the incoming light per metre out of the plane; it only scales the field plots.'),
    Param('n_port_modes', 'int', _DEFAULT_PORT_MODES, label='Reported port modes', min=1,
          help='Port modes per face in the result table and S-matrix extras; also the number of transmission_<k> '
               'scalar outputs.',
          tip='How many modes of each end are listed in the results.'),
)
_PORTS_DESCRIPTION = (
    "Ports and excitation. Result 'table', one row per reported port mode of each face (input face first = "
    'reflection, then output face = transmission): output_face, mode_number, n_eff, n_eff_imag (Im < 0 lossy), s_abs2 '
    '= |S|^2 of the bilinear-normalised amplitudes, phase_deg = arg S (reference planes = the window faces along '
    'propagation_axis; each mode real > 0 at its peak cell), power_fraction = |S|^2 p_out / p_in (p = flux per unit '
    'amplitude; = |S|^2 for lossless propagating modes). Port mode k = the k-th mode of the first / last section '
    '(input_mode ranking). Extras: wavelength, input_face, input_mode, input_power, transmission and reflection '
    '(summed over every mode of the face), s_matrix_real / s_matrix_imag = port S-matrix [[S11, S12], [S21, S22]] '
    "over the reported modes (lo first; S21 = lo -> hi), s_matrix_modes {'lo': n, 'hi': n}, s_matrix_power (p of "
    'each reported mode, lo first) and s_matrix_propagating (p above 1e-3 of the largest of its face), which the run '
    "conservation checks s_reciprocity and s_passivity read. Without this feature: mode 1 at 1 W/m from lo. At most "
    'one per physics.')
SECTION_TABLE_DESCRIPTION = (   # definition3d replaces 'along propagation_axis' and 'cell layers'
    "Sections of the last solve. Result 'table', one row per section from lo to hi: section (1-based), start and "
    'length [m] along propagation_axis, n_slices (cell layers), n_modes (modes found), n_eff_1 / n_eff_2 (Re n_eff '
    'of its first two modes), power_defect and reciprocity_defect of the interface to the next section (NaN for the '
    'last): power = max over propagating incident modes of |1 - power reflected and transmitted into propagating '
    'modes| (lossless lines without cpml only), reciprocity = max |S12 - S21^T| / max |S21| (0 for a complete basis; '
    'the n_modes convergence measure). Extra wavelength.')


def port_params():
    """eme_ports Params of em_eme (em_eme_3d replaces the face labels and the power unit)."""
    return _PORTS_PARAMS


def apply_ports(ctx, solver, feature_spec, values, selection):
    return solver.add_ports(values['input_face'], values['input_mode'], values['input_power'],
                            values['n_port_modes'])


def apply_section_table(ctx, solver, feature_spec, values, selection):
    return solver.add_section_table()


_SPARAMETERS_DESCRIPTION = (
    'S-parameters of the eme_ports port modes over every solved wavelength in the shared core.sparameters format: '
    "ports 'lo:k' / 'hi:k' = the first n_port_modes modes of each window face along the propagation axis that "
    'propagate at every solved wavelength (evanescent and PML modes are left out, counted in sparameter_source), S '
    'power-normalised from the bilinear amplitudes (S_ij sqrt(p_i / p_j), so |S_ij|^2 = power transfer; reference '
    'planes = the window faces, each mode real > 0 at its peak cell), every column measured (the cascade gives the '
    "whole matrix). Result 'table', one row per frequency (ascending): frequency [Hz], S<i>_<j>_re / _im; arrays "
    'frequency, wavelength, s_re / s_im (f, n, n); labels, port_modes, reference_planes, normalization (power), '
    "references (nominal 50 ohm), measured_ports, phase_reference; export_file / export_text ('<feature>.s<n>p', "
    f'with export on; {EXPORT_CLASH_NOTE}). Needs the eme_ports feature; its n_port_modes must not exceed the modes '
    'found at any wavelength.')


def apply_sparameters(ctx, solver, feature_spec, values, selection):
    return dict(values)   # the result reads the eme_ports monitor's history


def sparameters_result(session, solver, values, feature_spec, options) -> dict:
    """sparameter_result of ports_sparameters (_SPARAMETERS_DESCRIPTION)."""
    from ...core.sparameters import sparameter_result
    network = ports_sparameters(ports_monitor(solver), f'em_eme {feature_spec.name}')
    return sparameter_result(network, feature_spec.name if values['export'] else None, version=values['version'],
                             data_format=values['data_format'], frequency_unit=values['frequency_unit'])


def validate_sparameters(vctx, physics_spec, feature_spec, values):
    """An enabled eme_ports feature is required (its monitor holds the port S-matrix)."""
    if any(feature.enabled and feature.type == PORTS_FEATURE for feature in physics_spec.features):
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  'S-parameters read the port S-matrix of the eme_ports feature: add one')]


SPARAMETERS_FEATURE = FeatureType(
    SPARAMETERS, 'S-parameters', 'monitor', None, params=EXPORT_PARAMS, result_kind='table',
    description=_SPARAMETERS_DESCRIPTION,
    summary='Collects the scattering parameters between the guided modes of both ends at every solved wavelength and '
            'writes them to a Touchstone file.',
    apply=apply_sparameters, result=sparameters_result, validate=validate_sparameters)


def validate_ports(vctx, physics_spec, feature_spec, values):
    """input_mode above a non-zero n_modes: error; a second enabled eme_ports: error."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    n_modes = _settings_value(physics_spec, 'n_modes', 20)
    if isinstance(n_modes, int) and 0 < n_modes < values['input_mode']:
        issues.append(Issue('error', path, f"input_mode {values['input_mode']} exceeds n_modes {n_modes}"))
    ports = [feature.name for feature in physics_spec.features if feature.enabled and feature.type == PORTS_FEATURE]
    if len(ports) > 1 and ports[0] != feature_spec.name:
        issues.append(Issue('error', path, f"only one eme_ports feature per physics (the excitation): "
                                           f"'{ports[0]}' is already one"))
    return issues


def length_sweep_params(axis_text):
    """eme_length_sweep Params; axis_text names the propagation axis in the help texts."""
    return (
        Param('start', 'float', 0.0, label='Range start', unit='m',
              help=f'Lower end of the stretched range along {axis_text} (model coordinates).',
              tip='Where the part of the device whose length is varied begins, along the propagation direction.'),
        Param('stop', 'float', 1e-6, label='Range stop', unit='m',
              help=f'Upper end of the stretched range along {axis_text}; > start.',
              tip='Where the part of the device whose length is varied ends.'),
        Param('stretch_factors', 'float_list', list(_DEFAULT_STRETCH_FACTORS), label='Stretch factors', unit='1',
              min=0.0, min_exclusive=True,
              help='One re-cascade per factor (modes and interfaces reused), e.g. 0.5 .. 4 for a taper length scan.',
              tip='How much the part is stretched for each point of the curve: 2 makes it twice as long.'),
    )


LENGTH_SWEEP_DESCRIPTION = (
    'Cheap length scan of the last solve: the sections whose centre lies in [start, stop] get their lengths times '
    'each stretch factor and the S-matrix is re-cascaded from the kept interfaces (no mode solve; a taper staircase '
    "stays the same taper, longer). Result 'xy' versus the stretched range length [m] (factor order): series "
    'transmission_<k> (k = 1 .. n_port_modes), transmission, reflection, as the scalar outputs; extras '
    "stretch_factors, wavelength, n_sections_stretched. Keeps every solve's interface S-matrices (4 N^2 complex per "
    'section).')


def apply_length_sweep(ctx, solver, feature_spec, values, selection):
    return solver.add_length_sweep(values['start'], values['stop'], values['stretch_factors'])


def validate_length_sweep(vctx, physics_spec, feature_spec, values):
    """stop <= start or an empty factor list: error."""
    path = feature_path(physics_spec, feature_spec)
    issues = _range_issues(values, path)
    if not values['stretch_factors']:
        issues.append(Issue('error', path, 'stretch_factors is empty'))
    return issues


def length_sweep_feature(axis_text, summary):
    """FeatureType eme_length_sweep (2D and 3D)."""
    return FeatureType('eme_length_sweep', 'Length sweep', 'monitor', None, params=length_sweep_params(axis_text),
                       result_kind='xy', description=LENGTH_SWEEP_DESCRIPTION, summary=summary,
                       apply=apply_length_sweep, result=object_result(length_sweep_result),
                       validate=validate_length_sweep)


_LENGTH_SWEEP_SUMMARY = ('Transmission of the device when a part of it is made longer or shorter, without solving '
                         'its modes again: for example the transmission of a taper versus its length.')


def _range_issues(values, path):
    """stop <= start: error."""
    if values['stop'] > values['start']:
        return []
    return [Issue('error', path, f"stop ({values['stop']:.6g} m) must exceed start ({values['start']:.6g} m)")]


def _range_params(axis_text, what, start_tip, stop_tip):
    """start / stop Params of a range along the propagation axis selecting the sections whose centre lies in it."""
    return (Param('start', 'float', 0.0, label='Range start', unit='m',
                  help=f'Lower end of the {what} along {axis_text} (model coordinates).', tip=start_tip),
            Param('stop', 'float', 1e-6, label='Range stop', unit='m',
                  help=f'Upper end of the {what} along {axis_text}; > start.', tip=stop_tip))


def periodic_params(axis_text):
    """eme_periodic Params; axis_text names the propagation axis in the help texts."""
    return _range_params(axis_text, 'unit cell', 'Where the drawn period of the grating begins along the propagation '
                                                 'direction.', 'Where the drawn period ends.') + (
        Param('n_periods', 'int', _DEFAULT_PERIODS, label='Number of periods', min=1,
              help='The drawn unit cell stands for n_periods copies in a row (cost ~log2(n_periods) star products); '
                   'the sections after the range follow the last period, so the hi port plane lies (n_periods - 1) '
                   'periods beyond the window face. 1 = Bloch analysis only.',
              tip='How many times the drawn period repeats. The output part of the drawing follows the last one.'),
        Param('n_bloch_modes', 'int', 4, label='Reported Bloch modes', min=1,
              help='Forward Bloch modes listed in the result table.',
              tip='How many Bloch modes, the waves the repeated structure carries, are listed in the results.'))


PERIODIC_DESCRIPTION = (
    "Periodic block (gratings, Bragg mirrors, band edges): the sections whose centre lies in [start, stop] are one "
    'period, drawn once and repeated n_periods times: the unit-cell S-matrix (junction from its last to its first '
    'section, then its sections) raised to n_periods - 1 by star products is inserted after the drawn period, so '
    'port results, scalars and length sweep see the whole device (at least one section must follow the range when '
    'n_periods > 1); the field plot shows the first period, the sections after it the field leaving the last. Bloch '
    'modes: unit-cell eigenvectors (fields one period on = lam times the fields, lam = exp(-j K period)) from the '
    "generalised eigenproblem of its S-matrix. Result 'table' (forward modes: |lam| < 1, or |lam| = 1 with net "
    'forward power; least attenuated first): bloch_mode, n_bloch = Re K / k0 (unfolded to the Brillouin zone nearest '
    'the length-weighted mean Re n_eff of mode 1 over the cell), n_bloch_imag = Im K / k0 (< 0 decaying; a stop band '
    'when the dominant mode decays without loss), multiplier_abs = |lam| per period, phase_per_period_deg = Re K '
    'period [deg, in (-180, 180]], dominant_mode (the cell mode carrying most of it). Extras wavelength, period [m], '
    'n_periods, first_section / last_section (section table rows). At most one per physics.')
_PERIODIC_SUMMARY = ('A grating or other repeated structure drawn as one period: repeats it many times at almost no '
                     'cost and lists the waves it carries and where they are blocked (band gaps).')


def apply_periodic(ctx, solver, feature_spec, values, selection):
    return solver.add_periodic(values['start'], values['stop'], values['n_periods'], values['n_bloch_modes'])


def validate_periodic(vctx, physics_spec, feature_spec, values):
    """stop <= start, a second enabled eme_periodic: error."""
    path = feature_path(physics_spec, feature_spec)
    issues = _range_issues(values, path)
    blocks = [feature.name for feature in physics_spec.features if feature.enabled and feature.type == 'eme_periodic']
    if len(blocks) > 1 and blocks[0] != feature_spec.name:
        issues.append(Issue('error', path, f"only one eme_periodic feature per physics: '{blocks[0]}' is already one"))
    return issues


def periodic_feature(axis_text):
    """FeatureType eme_periodic (2D and 3D)."""
    return FeatureType('eme_periodic', 'Periodic block', 'monitor', None, params=periodic_params(axis_text),
                       result_kind='table', description=PERIODIC_DESCRIPTION, summary=_PERIODIC_SUMMARY,
                       apply=apply_periodic, result=object_result(periodic_result), validate=validate_periodic)


def bend_params(axis_text, reference_text, reference_tip):
    """eme_bend Params; reference_text describes the transverse reference coordinate."""
    return _range_params(axis_text, 'bend', 'Where the bent part begins, measured along the straightened guide.',
                         'Where the bent part ends, measured along the straightened guide.') + (
        Param('radius', 'float', 10e-6, label='Bend radius', unit='m',
              help=f'Radius R of the reference line ({reference_text}); > 0 bends toward lower coordinates (centre '
                   'of curvature at reference - R), < 0 the other way. Angle = range length / |R|; the centre of '
                   'curvature must lie outside the section line or cross-section.',
              tip='Radius of the bend at the reference position. Its sign sets the direction it turns.'),
        Param('reference', 'float', 0.0, label='Reference position', unit='m',
              help=f'{reference_text} (model coordinates) of the line whose radius is R: the drawn range length is its '
                   'arc length and the section n_eff its beta / k0.', tip=reference_tip))


def bend_validate(vctx, physics_spec, feature_spec, values):
    """stop <= start, radius 0, overlapping enabled bends: error."""
    path = feature_path(physics_spec, feature_spec)
    issues = _range_issues(values, path)
    if values['radius'] == 0.0:
        issues.append(Issue('error', path, 'radius must be non-zero (no bend: remove the feature)'))
    for feature in physics_spec.features:
        if feature.name == feature_spec.name:
            break
        if not (feature.enabled and feature.type == 'eme_bend' and isinstance(feature.params, dict)):
            continue
        start, stop = feature.params.get('start', 0.0), feature.params.get('stop', 1e-6)
        if isinstance(start, (int, float)) and isinstance(stop, (int, float)) and (
                values['start'] <= stop and start <= values['stop']):
            issues.append(Issue('error', path, f"its range overlaps eme_bend '{feature.name}'"))
    return issues


def apply_bend(ctx, solver, feature_spec, values, selection):
    solver.add_bend(values['start'], values['stop'], values['radius'], values['reference'])
    return None


def bend_feature(axis_text, reference_text, reference_tip, description):
    """FeatureType eme_bend (2D and 3D)."""
    return FeatureType('eme_bend', 'Bend', 'domain_condition', None,
                       params=bend_params(axis_text, reference_text, reference_tip), description=description,
                       summary='Makes part of the drawn straight waveguide a circular bend of the given radius: the '
                               'drawing is the bend straightened out.',
                       apply=apply_bend, validate=bend_validate)


BEND_DESCRIPTION_2D = (
    'Circular bend: the sections whose centre lies in [start, stop] along propagation_axis are a bend of radius R '
    'about the line coordinate reference, drawn straightened. Exact for the 2D line: each bent section solves the '
    'cylindrical operator (r / R^2) d/dr (r du/dr) + k0^2 q (r / R)^2 (r = R + line coordinate - reference; ez q = '
    'eps mu, hz with the em_fdfd_hz eps weights), so n_eff = beta / k0 at r = R, propagation e^{-j beta R theta}; '
    'straight - bent interfaces are mode-matched like any other (tight-bend radiation goes into the PML modes of cpml '
    'line faces). The field plot shows the straightened bend (the in-plane component along the axis is H_theta / '
    'E_theta); absorbed_power is the physical density, so its integral over the drawing misses the factor r / R. '
    'Ranges must not overlap.')


# ---- adjoint objective and design region (adjoint.py; optimization study) ----
_OBJECTIVE_MODE_QUANTITIES = ('transmission_mode', 'reflection_mode')
_OBJECTIVE_PARAMS = (
    Param('quantity', 'choice', 'transmission_mode', label='Quantity', choices=EME_OBJECTIVE_QUANTITIES,
          choice_labels=(('transmission_mode', 'Transmission into one mode'),
                         ('reflection_mode', 'Reflection into one mode'),
                         ('transmission', 'Total transmission'), ('reflection', 'Total reflection')),
          help='Power fraction of the excitation (eme_ports, else mode 1 from lo), as the scalar outputs: '
               'transmission_mode = into port mode mode_number of the output face (transmission_<k>), '
               'reflection_mode = back into that mode of the input face, transmission / reflection = summed over '
               'every mode of that face. J = sum of weight * quantity over the enabled adjoint_objective features.',
          tip='What this objective measures: the light reaching one mode or all modes of the output, or the light '
              'reflected back.'),
    Param('mode_number', 'int', 1, label='Mode number', min=1, visible_if=(('quantity', _OBJECTIVE_MODE_QUANTITIES),),
          help='Port mode of transmission_mode / reflection_mode (eme_ports input_mode ranking); at most n_modes when '
               'n_modes > 0.',
          tip='Which mode is measured: 1 is the fundamental mode.'),
    Param('weight', 'float', 1.0, label='Weight', unit='1',
          help='Factor in J: 1 maximises the quantity, -1 minimises it, 0 only records it.',
          tip='How much this measurement counts in the total objective: 1 to increase it, -1 to decrease it, 0 to only '
              'record it.'),
)
_OBJECTIVE_DESCRIPTION = (
    'Objective term of the EME cascade adjoint: weight times a port power fraction of the excitation, recorded every '
    'solve. Output field eps_sensitivity = dJ/d eps per unit area [1/m^2] of J (ez: eps_r; hz: the sum of the eps_xx '
    'and eps_yy terms), from the forward and one adjoint cascade field (no extra mode solve; computed when the field '
    'is read, on the design-region slices, or every slice without one). Exact for a complete basis (n_modes 0), else '
    'converging with n_modes. An eme_periodic drawn cell stands for all n_periods periods (its gradient sums every '
    'period). Port modes (first and last cell layer) are held fixed; sigma_e, poles and mu_r are not differentiated. '
    "An optimization study maximises J by the design_region densities. Result 'xy' versus vacuum wavelength: series "
    'value and weighted (unit 1); extras frequency, wavelength, quantity, mode_number, weight.')


def _settings_value(physics_spec, name, default):
    """Raw setting `name` of a physics spec, else default."""
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    return settings.get(name, default)


def _validate_objective(vctx, physics_spec, feature_spec, values):
    """mode_number above a non-zero n_modes: error; optimization study without an enabled design_region or (3D)
    shape_region of this physics: warning."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    n_modes = _settings_value(physics_spec, 'n_modes', 20)
    if (values['quantity'] in _OBJECTIVE_MODE_QUANTITIES and isinstance(n_modes, int)
            and 0 < n_modes < values['mode_number']):
        issues.append(Issue('error', path, f"mode_number {values['mode_number']} exceeds n_modes {n_modes}"))
    if vctx.study_type == OPTIMIZATION_STUDY and not any(
            feature.enabled and feature.type in DESIGN_FEATURE_TYPES for feature in physics_spec.features):
        issues.append(Issue('warning', path, 'no enabled design region on this physics writes the permittivity this '
                                             'objective reads: unless a region of another physics writes it on the '
                                             'same mesh, the design does not change this objective, which adds a '
                                             'constant to J and no gradient; add one or disable this objective'))
    return issues


def _apply_objective(ctx, solver, feature_spec, values, selection):
    return solver.add_objective(values['quantity'], values['mode_number'], values['weight'])


# no memory estimate of its own: one EpsSensitivity per physics, counted once by the physics estimators
OBJECTIVE_FEATURE = FeatureType(   # definition3d replaces its description and summary
    'adjoint_objective', 'Optimization objective', 'monitor', None, params=_OBJECTIVE_PARAMS, result_kind='xy',
    description=_OBJECTIVE_DESCRIPTION,
    summary='Marks a transmitted or reflected power fraction as a goal, so the solver also maps where a small change '
            'of the material would raise or lower it. Use it to optimise the device.',
    apply=_apply_objective, result=object_result(objective_result), validate=_validate_objective)
_FDFD_DESIGN_REGION = design_region_feature(loss=False)
_DESIGN_DESCRIPTION = (
    'Density design region on the selected domains: each window cell density rho in [0, 1] is conic-filtered and '
    'tanh-projected to rho_bar, which sets eps_r (ez) or eps_xx and eps_yy (hz, isotropic), overwriting the material '
    'permittivity; map and chain rule as the em_fdfd_* design_region. The optimization study varies rho to maximise '
    'the adjoint_objective sum J; other studies solve initial_density. Keep the region off the first and last cell '
    'layer along propagation_axis (port sections: the build refuses it). Every distinct slice of the region is its '
    'own section (one mode solve each per evaluation). Regions of one physics must not share cells. Output field '
    "design_density = rho_bar (0 outside). Result 'xy' versus iteration (0 = initial): series objective (J, unit 1) "
    'and grayness (mean 4 rho_bar (1 - rho_bar), 0 = binary); extras n_cells, eps_min, eps_max, mean_density, '
    'final_grayness, fill_fraction, eta_sensitivity (dJ/d projection_eta at the last evaluated design, unit 1; NaN outside an '
    'optimization study or without a projection), note.')


_FEATURES = (
    FeatureType(PORTS_FEATURE, 'Ports', 'source', None, params=_PORTS_PARAMS, result_kind='table',
                description=_PORTS_DESCRIPTION,
                summary='The input and output of the device: which mode comes in, and how much of it is reflected '
                        'and transmitted into each mode.',
                apply=apply_ports, result=object_result(ports_result), validate=validate_ports),
    SPARAMETERS_FEATURE,
    FeatureType('eme_section_table', 'Section table', 'monitor', None, result_kind='table',
                description=SECTION_TABLE_DESCRIPTION,
                summary='Lists the slices the device was cut into, with their length, effective indices and how '
                        'accurately neighbouring slices are joined.',
                apply=apply_section_table, result=object_result(section_table_result)),
    length_sweep_feature('propagation_axis', _LENGTH_SWEEP_SUMMARY),
    periodic_feature('propagation_axis'),
    bend_feature('propagation_axis', 'the coordinate along the line axis (the other in-plane axis)',
                 'Position across the waveguide, usually its centre, at which the bend has exactly the given radius.',
                 BEND_DESCRIPTION_2D),
    FeatureType('pec_domain', 'Perfect electric conductor', 'domain_condition', 'domain',
                description='Perfect electric conductor: cells whose centre lies in the selected domains are inactive '
                            'in every section line (ez: u = 0; hz: adjacent faces carry no tangential E), staircased.',
                summary='Turns the selected domains into a perfect metal, following the mesh cells.',
                apply=apply_pec, memory_estimate=pec_memory_estimate(0)),
    OBJECTIVE_FEATURE,
    replace(_FDFD_DESIGN_REGION, description=_DESIGN_DESCRIPTION),
)


# ---- validation ----
_SHARED_VALIDATE = make_validate_physics(EME_PERMITTIVITY_SLOTS, time_domain=False,
                                         solved_wavelengths=all_solved_wavelengths)


def other_em_issues(vctx, path, type_name=TYPE_NAME):
    """Error when another family-'em' type shares the model with type_name (one EM formulation per model)."""
    others = [f"'{physics.name}' ({physics_type.name})"
              for physics, physics_type in known_physics(vctx.spec, vctx.registry)
              if physics_type.family == EM_FAMILY and physics_type.name != type_name]
    if not others:
        return []
    return [Issue('error', path, f"{type_name} solves the model by eigenmode expansion and cannot share it with "
                                 f"{', '.join(others)}; use a separate model")]


def _face_issues(settings_values, path):
    """Propagation-axis faces: periodic / mirrors error, cpml info (unused padding); transverse cpml info."""
    axis = settings_values['propagation_axis']
    line_axis = 'y' if axis == 'x' else 'x'
    issues = []
    for side in ('lo', 'hi'):
        face = f'{axis}_{side}'
        value = settings_values[f'bc_{face}']
        if value in ('periodic', 'symmetric', 'antisymmetric'):
            issues.append(Issue('error', path, f"bc_{face} = {value}: the faces along propagation_axis are "
                                               f"semi-infinite ports (periodic sections are not supported); use pec"))
        elif value == 'cpml':
            issues.append(Issue('info', path, f'bc_{face} = cpml adds PML cells the EME never reads (its ports are '
                                              f'semi-infinite); pec avoids that memory'))
    if 'cpml' in (settings_values[f'bc_{line_axis}_lo'], settings_values[f'bc_{line_axis}_hi']):
        issues.append(Issue('info', path, f'cpml on the {line_axis} faces: the section modes localised in the PML '
                                          f'are kept and carry the radiation, so the results converge more slowly in '
                                          f'n_modes; check the section table reciprocity_defect'))
    return issues


def _line_cells(mesh, settings_values):
    """(line cells incl. padding, window slices along the propagation axis) of a MeshEstimate."""
    axis = settings_values['propagation_axis']
    sides = mesh.npml_sides
    if axis == 'x':
        return int(mesh.ny), int(mesh.nx) - sides['x_lo'] - sides['x_hi']
    return int(mesh.nx), int(mesh.ny) - sides['y_lo'] - sides['y_hi']


def _size_issues(vctx, settings_values, path):
    """Info on the slice count and the line size; n_modes above the line cells: info (capped)."""
    if vctx.mesh is None:
        return []
    line_cells, slices = _line_cells(vctx.mesh, settings_values)
    n_modes = settings_values['n_modes']
    issues = [Issue('info', path, f'{slices} slices along {settings_values["propagation_axis"]} (at most that many '
                                  f'sections, one mode solve per distinct section) on lines of {line_cells} cells')]
    if n_modes > line_cells:
        issues.append(Issue('info', path, f'n_modes {n_modes} exceeds the {line_cells} line cells: every mode of a '
                                          f'line is used (a complete basis, as n_modes = 0)'))
    return issues


def section_tolerance_issues(vctx, settings_values, path):
    """Optimization study: overridable refusal of section_tolerance > 0 (the EME misses small design changes there)."""
    if vctx.study_type != OPTIMIZATION_STUDY or not settings_values['section_tolerance'] > 0.0:
        return []
    return [refusal_issue(
        vctx.spec, path, 'section_tolerance > 0 merges slices whose permittivity differs, so the EME does not follow '
        'small design changes there (no gradient); use 0', 'the objective sees only the first slice of every merged '
        'section and jumps where a design change splits one, while the gradient counts every slice as if it were '
        'solved: the line search can stall and the optimum is rough. A tolerance well below the design steps keeps '
        'both small')]


def _optimization_issues(vctx, settings_values, path):
    """Optimization study: the section tolerance; info on a truncated basis (approximate gradient)."""
    if vctx.study_type != OPTIMIZATION_STUDY:
        return []
    issues = section_tolerance_issues(vctx, settings_values, path)
    if settings_values['n_modes'] != 0:
        issues.append(Issue('info', path, f"n_modes {settings_values['n_modes']}: the adjoint gradient is exact for a "
                                          'complete basis (n_modes 0) and approximate for a truncated one, which can '
                                          'slow the L-BFGS-B line search'))
    return issues


def _validate_physics(vctx, physics_spec, settings_values):
    """The shared EM checks (pairing, materials, slot writers, resolution at every solved wavelength), the unused
    wavelength setting, other EM types, the port / transverse faces, the sizes and the optimization rules."""
    path = ('physics', physics_spec.name)
    issues = _SHARED_VALIDATE(vctx, physics_spec, settings_values)
    issues.extend(unused_wavelength_issues(vctx, settings_values, path))
    issues.extend(other_em_issues(vctx, path))
    issues.extend(_face_issues(settings_values, path))
    issues.extend(_size_issues(vctx, settings_values, path))
    issues.extend(_optimization_issues(vctx, settings_values, path))
    return issues


# ---- build, scalars, memory ----
def _create(ctx, physics_spec, settings_values):
    """EMEPhysics at the first solved wavelength with its dispersive poles and their background permittivity written
    into eps_r, eps_xx, eps_yy; never finalizes."""
    solver = EMEPhysics(ctx.domain, polarization=settings_values['polarization'],
                        propagation_axis=settings_values['propagation_axis'],
                        boundary_config=ctx.domain.boundary_config,
                        wavelength=first_solved_wavelength(ctx, settings_values), n_modes=settings_values['n_modes'],
                        section_tolerance=settings_values['section_tolerance'])
    write_dispersive_materials(ctx, physics_spec, solver, EME_PERMITTIVITY_ARRAYS)
    follow_wavelength_setting(ctx, physics_spec, settings_values, solver)
    return solver


def follow_wavelength_setting(ctx, physics_spec, settings_values, solver):
    """A reused sweep build re-sets the wavelength setting (EMEBase.set_wavelength). 2D and 3D create; also in a
    frequency_domain study, whose own wavelengths override it (sweep_reuse.unfollowed_values expects a follower for
    every flagged value a live parameter reaches)."""
    ctx.follow_parameters(physics_spec.settings, settings_values, ('wavelength',), solver.set_wavelength, solver,
                          f"physics '{physics_spec.name}' wavelength")


def _port_mode_count(physics_spec):
    """n_port_modes of the first enabled eme_ports feature (plain int), else the default."""
    for feature in physics_spec.features:
        if feature.enabled and feature.type == PORTS_FEATURE and isinstance(feature.params, dict):
            value = feature.params.get('n_port_modes', _DEFAULT_PORT_MODES)
            return value if isinstance(value, int) and value >= 1 else _DEFAULT_PORT_MODES
    return _DEFAULT_PORT_MODES


def scalar_outputs(settings_values, physics_spec):
    """transmission_1 .. transmission_<n_port_modes>, transmission, reflection (EMEBase.scalars)."""
    return (*(f'transmission_{number}' for number in range(1, _port_mode_count(physics_spec) + 1)),
            'transmission', 'reflection')


SCALAR_OUTPUTS_HELP = (
    'Power fractions (unit 1) of the excitation (eme_ports, else mode 1 from lo), last solve: transmission_<k> into '
    'port mode k of the output face (k = 1 .. n_port_modes, modes found only), transmission and reflection summed '
    'over every mode of the output / input face (|S|^2 p_out / p_in; lossless: transmission + reflection = 1, kept '
    'PML modes included). NaN plus a run-log warning when missing (evanescent input mode, too few modes). Example '
    'derived value {"name": "T1", "expression": "eme_transmission_1"}.')


# host float64 temporaries of the density in solver._cascade_sensitivity (gradient sum, cell areas, quotient)
_SENSITIVITY_TEMPORARIES = 3


def length_sweep_host_items(features, n_modes):
    """Host item of the stacked length-sweep re-cascade (one chunk of stretch factors; the monitors record one after
    another), () without an enabled eme_length_sweep (2D and 3D)."""
    counts = [len(values) if isinstance(values, (list, tuple)) else len(_DEFAULT_STRETCH_FACTORS)
              for values in (feature.params.get('stretch_factors') for feature in features
                             if feature.type == 'eme_length_sweep' and isinstance(feature.params, dict))]
    if not counts:
        return ()
    batch = min(max(counts), length_sweep_chunk(n_modes))
    return ((f'length-sweep stacked star products ({LENGTH_SWEEP_LIVE_BLOCKS} N^2 per stretch factor of a chunk)',
             batch * LENGTH_SWEEP_LIVE_BLOCKS * COMPLEX128_BYTES * n_modes ** 2),)


def _memory_estimate(settings_values, mesh, context):
    """PhysicsType.memory_estimate of em_eme: 6 (hz 5) float32 device grids and the field upload transient; host items
    mostly (comments), the adjoint sensitivity cache among them."""
    line_cells, slices = _line_cells(mesh, settings_values)
    n_modes = min(settings_values['n_modes'] or line_cells, line_cells)
    n_cells = int(mesh.n_cells)
    mode_set_bytes = COMPLEX128_BYTES * (3 * n_modes * line_cells + line_cells + 2 * n_modes)
    # host: mode-set cache (capped), per section 4 N^2 partial cascades + 4 N^2 interfaces (every slice taken as a
    # section: an upper figure), the material stack, the reconstructed field and the q_abs inputs
    cache_item = ('mode-set cache (capped)', min(slices * mode_set_bytes, MODE_CACHE_BYTES))
    cascade_item = ('partial cascades and interfaces (8 N^2 per section)', 8 * COMPLEX128_BYTES * n_modes ** 2 * slices)
    stack_item = ('host material stack', _MATERIAL_ROWS * FLOAT64_BYTES * n_cells)
    field_items = (('reconstructed field (complex u, in-plane |field|^2)',
                    (COMPLEX128_BYTES + FLOAT64_BYTES) * n_cells),
                   ('absorbed power inputs (Gauss mean |E|^2, loss)', 2 * FLOAT64_BYTES * n_cells))
    host_items = (cache_item, cascade_item, stack_item, *field_items)
    run_items = []
    # _reconstruct uploads one float32 full grid at a time (field arrays, q_abs) and frees it after the copy
    transient_items = [('field reconstruction', 'field upload (float32, one array at a time)',
                        FLOAT32_BYTES * n_cells)]
    fields = [label for label, _ in field_items] + [HeldObject(transient_items[0][1], until='fields')]
    features = [feature for feature in context.physics_spec.features if feature.enabled]
    adjoint = any(feature.type == 'adjoint_objective' for feature in features)
    adjoint_labels = []
    if adjoint:   # one EpsSensitivity per physics (EMEBase._sensitivity), however many objectives
        # solver._cascade_sensitivity: host on either backend (the renderer uploads the density's read window)
        n_gradients = 1 if settings_values['polarization'] == 'ez' else 2   # ez eps_r; hz eps_xx, eps_yy
        host_items += ((f'host adjoint sensitivity ({n_gradients} x float64 gradients and float32 density kept, '
                        f'{_SENSITIVITY_TEMPORARIES} x float64 density temporaries)',
                        ((n_gradients + _SENSITIVITY_TEMPORARIES) * FLOAT64_BYTES + FLOAT32_BYTES) * n_cells),)
        adjoint_labels.append(host_items[-1][0])
    periods = [feature.params.get('n_periods', _DEFAULT_PERIODS) for feature in features
               if feature.type == 'eme_periodic' and isinstance(feature.params, dict)]
    if adjoint and periods and isinstance(periods[0], int) and periods[0] > 1:
        host_items += (('periodic adjoint: partial cascades between the periods (2 N^2 each)',
                        2 * COMPLEX128_BYTES * n_modes ** 2 * periods[0]),)
        adjoint_labels.append(host_items[-1][0])
    sweep_items = length_sweep_host_items(features, n_modes)
    host_items += sweep_items
    method = eme_method(
        axis=settings_values['propagation_axis'], slices=slices, line_cells=line_cells,
        section_text=f'the line of {line_cells} cells across it', n_modes=n_modes,
        wavelengths=study_wavelengths(settings_values, context), repeats=optimization_repeats(context),
        cache_bytes=MODE_CACHE_BYTES, stack=(stack_item[0],), modes_cache=(cache_item[0],),
        cascade=(cascade_item[0], *(label for label, _ in sweep_items)), fields=fields, adjoint=adjoint_labels,
        polarization=settings_values['polarization'])
    # re, im, e_intensity, h_abs (ez only: hz reads |hz| from re / im), q_abs, the other polarisation's zeros
    grids = 6 if settings_values['polarization'] == 'ez' else 5
    return MemoryEstimate.from_items(((f'EME fields and q_abs ({grids} x float32)', grids * FLOAT32_BYTES * n_cells),),
                                     host_items=host_items, run_items=run_items, transient_items=transient_items,
                                     methods=(method,))


def optimization_repeats(context) -> str:
    """The solve method's sentence on what repeats the steps in an optimization study ('' elsewhere: the wavelengths
    say it)."""
    return (' Every step repeats for each design the optimizer tries.'
            if context.spec.study.type == OPTIMIZATION_STUDY else '')


# ---- run-time estimate (shared with definition3d) ----
# distinct sections per solve as a fraction of the window slices (calibrate from summary solvers.<physics> counters
# sections / (solves x slices)): a taper makes every slice a section, a straight MMI or coupler a handful
SECTIONS_PER_SLICE_GUESS = 0.25
# gemm-rate equivalent host flops of the 2D line eigensolvers (LAPACK runs below the gemm rate; calibrate from the
# mode-solve share of solve_seconds): dense complex eigvals per m^3, dense real eigh per m^3 (periodic lines), real
# tridiagonal bisection + inverse iteration per m x mode
COMPLEX_LINE_EIG_FLOPS = 50.0
REAL_LINE_EIG_FLOPS = 10.0
TRIDIAGONAL_EIG_FLOPS = 100.0
# complex multiply-adds / N^3 of one Redheffer star: 2 LUs (2/3 each) with 2 N right-hand columns (2 per N), 8 products
STAR_COMPLEX_PRODUCTS = 2.0 * (2.0 / 3.0 + 4.0) + 8.0
_MATERIAL_ROWS = 7   # read arrays (hz 5), pole regions, PEC: a typical count (memory and time estimates)


def physics_counter(context, name):
    """summary.json path of the EME physics' own work counter `name` (EMEBase.work_counters)."""
    return ('solvers', context.name, 'counters', name)


def lossy_materials(context):
    """True when a material sets sigma_e / sigma_m or carries Drude / Lorentz poles (complex section operators)."""
    if context.material_sets('sigma_e') or context.material_sets('sigma_m'):
        return True
    return any(poles for _, _, poles in spec_merged_materials(context.spec))   # None: reported by validate


def eme_solves(context):
    """(EME solves, count kind, limit): stationary = the static solves, frequency_domain x its wavelengths,
    optimization its design evaluations (a guess below the evaluation limit)."""
    if context.study.type == OPTIMIZATION_STUDY:
        return optimization_evaluations(context)
    solves, kind, limit = context.static_solves()
    if context.study.type == FREQUENCY_DOMAIN_STUDY:
        points = context.count('harmonic_points', 1)
        return solves * points, kind, None if limit is None else limit * points
    return solves, kind, limit


def _star_flops(n_modes):
    return 8.0 * STAR_COMPLEX_PRODUCTS * float(n_modes) ** 3


def shared_design_features(context) -> list:
    """The enabled design / shape regions of an optimization study on this physics and on others of its type (another
    wavelength: they write the same permittivity); [] elsewhere. context: a MemoryContext or TimeContext."""
    if context.spec.study.type != OPTIMIZATION_STUDY:
        return []
    return [feature for physics in context.spec.physics if physics.type == context.physics_spec.type
            for feature in physics.features if feature.enabled and feature.type in DESIGN_FEATURE_TYPES]


def design_slices(context, slices, axis):
    """Slices along `axis` ('x', 'y'; 3D 'z') crossed by the design regions (shared_design_features): a varying design
    makes each one a section of its own, changed by every design."""
    axes = 'xyz' if axis == 'z' else 'xy'
    return min(sum(context.selection_window_cells(feature.selection, axes)[axes.index(axis)]
                   for feature in shared_design_features(context)), slices)


def shared_time_estimate(context, slices, n_modes, transverse_points, solve_ops, mode_ops, mode_set_bytes,
                         design_slices=0):
    """(TimeEstimate, (mode solves, limit)) of the work em_eme / em_eme_3d share (timed by solve_seconds): per solve
    solve_ops, per section (design_slices + SECTIONS_PER_SLICE_GUESS of the other slices, at most all) mode_ops, its
    cascade and interface, field re-solves beyond the mode cache, length-sweep re-cascades, the periodic link."""
    solves, kind, limit = eme_solves(context)
    bound = solves if kind != 'guess' else limit
    fixed_sections = (max(1.0, SECTIONS_PER_SLICE_GUESS * (slices - design_slices)) if slices > design_slices else 0.0)
    per_solve = design_slices + fixed_sections
    sections = solves * per_solve
    section_limit = None if bound is None else bound * slices
    cached = MODE_CACHE_BYTES // max(int(mode_set_bytes), 1)
    # an optimization solves the sections outside the design region once (kept in the mode cache)
    mode_solves = (solves * design_slices + fixed_sections if design_slices and per_solve <= cached else sections)
    resolves = solves * max(per_solve - cached, 0.0)
    resolve_limit = None if bound is None else bound * max(slices - cached, 0)
    seconds = physics_counter(context, 'solve_seconds')
    star = te.DenseFlops(_star_flops(n_modes), host=True)
    interface = (te.DenseFlops(8.0 * (2.0 * n_modes ** 2 * transverse_points + 10.0 * n_modes ** 3), host=True),
                 te.PythonCalls(20))   # two overlaps, two reflections, transmissions, defects
    items = [te.TimeItem(EME_SOLVES_ITEM, 'solve', solves, kind, solve_ops,
                         limit=limit, counter=physics_counter(context, 'solves'), seconds_counter=seconds),
             te.TimeItem(SECTION_MODES_ITEM, 'section', mode_solves, 'guess', mode_ops, limit=section_limit,
                         counter=physics_counter(context, 'mode_solves'), seconds_counter=seconds),
             te.TimeItem(SECTION_CASCADE_ITEM, 'section', sections, 'guess',
                         ((1.0, star), te.PythonCalls(30)), limit=section_limit,   # two half stars per section
                         counter=physics_counter(context, 'sections'), seconds_counter=seconds),
             te.TimeItem(INTERFACES_ITEM, 'interface', solves * (per_solve - 1.0), 'guess', interface,
                         limit=None if bound is None else bound * max(slices - 1, 0),
                         counter=physics_counter(context, 'interfaces'), seconds_counter=seconds)]
    if resolves > 0:
        items.append(te.TimeItem(FIELD_RESOLVES_ITEM, 'section', resolves, 'guess', mode_ops,
                                 limit=resolve_limit, counter=physics_counter(context, 'mode_resolves'),
                                 seconds_counter=seconds))
    features = [feature for feature in context.physics_spec.features
                if feature.enabled and isinstance(feature.params, dict)]
    sweeps = [feature.params.get('stretch_factors') for feature in features if feature.type == 'eme_length_sweep']
    factors = sum(len(values) if isinstance(values, (list, tuple)) else len(_DEFAULT_STRETCH_FACTORS)
                  for values in sweeps)
    periods = [feature.params.get('n_periods', _DEFAULT_PERIODS) for feature in features
               if feature.type == 'eme_periodic']
    periodic = bool(periods) and isinstance(periods[0], int)
    # unit cell, star powers by squaring, link (assemble_total rebuilds it for every stretch factor too)
    link_stars = 2 * math.ceil(math.log2(max(periods[0], 2))) + 2 if periodic else 0
    if factors:
        items.append(te.TimeItem(LENGTH_SWEEP_ITEM, 'section', sections * factors, 'guess', (star,),
                                 limit=None if section_limit is None else section_limit * factors,
                                 seconds_counter=seconds))
        if link_stars:
            items.append(te.TimeItem(LENGTH_SWEEP_LINKS_ITEM, 'solve', solves * factors, kind,
                                     ((link_stars, star),), limit=None if limit is None else limit * factors,
                                     seconds_counter=seconds))
    if periodic:
        bloch = te.DenseFlops(3.0 * COMPLEX_LINE_EIG_FLOPS * (2.0 * n_modes) ** 3, host=True)   # generalised eig
        items.append(te.TimeItem(PERIODIC_LINK_ITEM, 'solve', solves, kind, ((link_stars, star), bloch),
                                 limit=limit, seconds_counter=seconds))
    mode_limit = None if section_limit is None else section_limit + resolve_limit
    return te.TimeEstimate(tuple(items)), (mode_solves + resolves, mode_limit)


def adjoint_time_estimate(context, n_modes, n_cells):
    """Optimization: one cascade adjoint gradient per design evaluation (a guess: field products of the design slices);
    elsewhere an enabled adjoint_objective is not estimated (computed only when eps_sensitivity is read)."""
    if context.study.type == OPTIMIZATION_STUDY:
        # host only (2D: the gradients and density never reach the device): the slice products, then the density
        # (gradient sum, cell areas, quotient, float32 cast: about 6 float64 streams)
        ops = (te.DenseFlops(8.0 * 24.0 * n_modes * n_cells, host=True), te.HostStream(12.0 * FLOAT64_BYTES * n_cells),
               te.PythonCalls(100))
        evaluations, kind, limit = optimization_evaluations(context)
        return te.TimeEstimate((te.TimeItem(ADJOINT_GRADIENTS_ITEM, 'gradient', evaluations, kind, ops,
                                            limit=limit),))
    if any(feature.enabled and feature.type == 'adjoint_objective' for feature in context.physics_spec.features):
        return te.TimeEstimate(not_estimated=('adjoint sensitivity (computed when eps_sensitivity is read)',))
    return te.TimeEstimate()


def _line_mode_ops(line_cells, n_modes, complex_line, periodic):
    """Host ops of one section line's solve_slab_modes (PML modes kept) and ModeSet: real lines a tridiagonal
    (periodic: dense) eigh, complex ones dense eigvals + inverse iteration, long complex lines tridiagonal ARPACK."""
    m, n = float(line_cells), float(n_modes)
    common = (te.HostStream(COMPLEX128_BYTES * (20.0 * m + 10.0 * m * n)), te.PythonCalls(30 + 5 * n))
    if not complex_line:
        return common + (te.DenseFlops(REAL_LINE_EIG_FLOPS * m ** 3 if periodic else TRIDIAGONAL_EIG_FLOPS * m * n,
                                       host=True),)
    wanted = 2 * int(n) + 10
    if m > DENSE_COMPLEX_MAX_CELLS and wanted < m - 1:
        basis = arnoldi_basis_size(wanted, int(m))
        applications = APPLICATIONS_PER_BASIS_GUESS * basis
        return common + ((applications, te.HostStream(8.0 * COMPLEX128_BYTES * m)),
                         (applications, te.DenseFlops(16.0 * m * basis, host=True)), te.PythonCalls(applications))
    return common + (te.DenseFlops(COMPLEX_LINE_EIG_FLOPS * m ** 3, host=True),
                     te.HostStream(30.0 * COMPLEX128_BYTES * m * n))


def _time_estimate(settings_values, mesh, context):
    """Shared section work (shared_time_estimate) on the section lines, one solve_slab_modes per section (complex with
    cpml line faces, loss or poles); per solve the host stack, the 3-point Gauss field reconstruction and its uploads;
    optimization: a cascade adjoint gradient per iteration."""
    line_cells, slices = _line_cells(mesh, settings_values)
    n_modes = min(settings_values['n_modes'] or line_cells, line_cells)
    n_cells = float(mesh.n_cells)
    line_axis = 'y' if settings_values['propagation_axis'] == 'x' else 'x'
    faces = (settings_values[f'bc_{line_axis}_lo'], settings_values[f'bc_{line_axis}_hi'])
    complex_line = 'cpml' in faces or lossy_materials(context)
    uploads = 5.0 if settings_values['polarization'] == 'ez' else 4.0   # field arrays (hz: no h_abs) and q_abs
    # host stack (download on the gpu), slice stack / comparisons / digests; u and the in-plane field at 3 Gauss points
    # of both directions, wall cells / intensities / loss, the field and q_abs uploads
    solve_ops = (te.Transfer(_MATERIAL_ROWS * FLOAT32_BYTES * n_cells),
                 te.HostStream(3.0 * _MATERIAL_ROWS * FLOAT64_BYTES * n_cells),
                 te.DenseFlops(8.0 * 12.0 * n_modes * n_cells, host=True),
                 te.HostStream(12.0 * FLOAT64_BYTES * n_cells),
                 te.Transfer(uploads * FLOAT32_BYTES * n_cells), te.PythonCalls(100))
    mode_set_bytes = COMPLEX128_BYTES * (3 * n_modes * line_cells + line_cells + 2 * n_modes)
    n_design_slices = design_slices(context, slices, settings_values['propagation_axis'])
    shared, _ = shared_time_estimate(context, slices, n_modes, line_cells, solve_ops,
                                     _line_mode_ops(line_cells, n_modes, complex_line, 'periodic' in faces),
                                     mode_set_bytes, n_design_slices)
    return te.combine((shared, adjoint_time_estimate(context, n_modes, n_cells)))


# ---- type ----
_DESCRIPTION = (
    'Bidirectional eigenmode expansion (EME) of a 2D in-plane device cut into sections along propagation_axis, for '
    'long devices (tapers, MMIs, couplers, gratings) where em_fdfd_* would be large. Each section line is solved once '
    'for n_modes slab modes (em_fdfd_ez / _hz line stencil, transverse bc_* faces, PML modes kept as radiation; '
    'repeated material rows reuse their modes), normalised to the unconjugated <e, h> = 1 (orthogonal also when '
    'lossy); interfaces are mode-matched by these overlaps (R = (I + P P^T)^-1 (I - P P^T), T = P^T (I + R)) and '
    'S-matrices cascaded by Redheffer star products (stable with evanescent modes). Exact for a complete basis '
    '(n_modes 0), else converging in n_modes. Outputs of the excitation (eme_ports), from the reconstructed phasor at '
    'cell centres (sum of a_n e^{-j k_n s} + b_n e^{-j k_n (L - s)} per section): <pol>_re / _im / _abs / _phase of '
    'the out-of-plane field (the other polarisation reads 0), e_abs (primary), e_intensity, h_abs (in-plane component '
    'along the axis from line differences, face mean), absorbed_power = 1/2 omega eps0 (-Im eps) times the 3-point '
    'Gauss cell mean of |E|^2 along the axis (integrates to 1 - T - R of a lossy guide between lossless ports), and '
    'the materials. em_heat_joule reads absorbed_power (last solve); heat_em_thermo_optic / Pockels write eps_r, '
    'eps_xx, eps_yy. Studies: stationary (a solve whenever materials changed), frequency_domain (one solve per '
    'wavelength) and optimization (design_region + adjoint_objective, ez or hz). Bloch k is not supported; cannot '
    'share the model with another EM type.')

EM_EME = PhysicsType(
    name=TYPE_NAME,
    label='Electromagnetic Waves, eigenmode expansion (2D)',
    family=EM_FAMILY,
    group='em',
    spaces_2d=('planar',),
    default_instance_name='eme',
    description=_DESCRIPTION,
    summary='Light through a device that is long in one direction, such as a taper or a coupler, computed by '
            'cutting it into slices with their own guided modes: transmission and reflection of each mode.',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    unset_values=em_unset_values(_MATERIAL_PROPERTIES, EME_PERMITTIVITY_SLOTS, ('pec_domain', 'design_region')),
    material_schema=EM_MATERIAL_SCHEMAS['modes'],
    state_fields=tuple(EME_FIELD_INFOS[name] for name in ('ez_re', 'ez_im', 'hz_re', 'hz_im', 'e_intensity',
                                                           *EME_PERMITTIVITY_ARRAYS, 'sigma_e')),
    output_fields=tuple(EME_FIELD_INFOS.values()),
    source_slots=source_slot_docs(EME_PERMITTIVITY_SLOTS),
    supported_studies=(STATIONARY_STUDY, FREQUENCY_DOMAIN_STUDY, OPTIMIZATION_STUDY),
    default_study={'type': STATIONARY_STUDY},
    uses_dispersion=True,
    counts_undamped_poles=True,
    create=_create,
    domain_requirements=quasi_static_domain_requirements,
    shortest_wavelength=shortest_solved_wavelength,
    validate=_validate_physics,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=scalar_outputs,
    scalar_outputs_help=SCALAR_OUTPUTS_HELP,
    backends=('gpu', 'cpu'),   # host line solves / cascade, fields on the Domain's xp
)


def _selftest_cases():
    """The em_eme / em_eme_3d SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests import EME_SELFTEST_CASES
    from .selftests3d import EME_3D_SELFTEST_CASES
    from .selftests_adjoint import EME_ADJOINT_SELFTEST_CASES
    from .selftests_backend import EME_BACKEND_SELFTEST_CASES
    from .selftests_design3d import EME_DESIGN_3D_SELFTEST_CASES
    return (*EME_SELFTEST_CASES, *EME_ADJOINT_SELFTEST_CASES, *EME_3D_SELFTEST_CASES, *EME_DESIGN_3D_SELFTEST_CASES,
            *EME_BACKEND_SELFTEST_CASES)


def register(registry):
    """Register em_eme and em_eme_3d (after the physics/em types: their material Params stay first per name), their
    templates, then the selftest loader."""
    from .definition3d import EM_EME_3D   # imports this module's shared feature pieces
    from .selftests3d import EME_3D_TEMPLATES
    registry.register_physics(EM_EME)
    registry.register_physics(EM_EME_3D)
    for template in (*EME_TEMPLATES, *EME_3D_TEMPLATES):
        registry.register_template(*template)
    registry.register_selftests(_selftest_cases)
