"""Model-layer pieces of the 2D solid_mechanics frequency response and anisotropic stiffness: the
admittance feature, their validation rules and the host memory items; imported by definition.py."""
from ...core.memory_estimate import FLOAT64_BYTES, INT32_BYTES, superlu_host_bytes
from ...model.definition_helpers import (evaluates_to, is_axisymmetric, merged_materials, moves_with_a_film,
                                         on_tetrahedra,
                                         on_triangles)
from ...model.schema import (FREQUENCY_RESPONSE_STUDY, OPTOMECHANICAL_STUDIES, TIME_DEPENDENT_STUDY, FeatureType,
                             Issue, Param, feature_path)
from .bvd import FIT_KEYS
from .definition_common import MODAL_STUDIES, mixed_formulation, modal_study_issues
from .definition_mode_energy import MODE_ENERGY_FEATURE
from .frequency_response import ADMITTANCE_SERIES, AdmittanceMonitor, admittance_result, driven_electrode
from .materials import LOSS_ARRAYS, SHEAR_COUPLING_ARRAYS, STIFFNESS_TENSOR_ARRAYS

# features that take the Q of the undamped modes of a 2D rectangular mesh from mechanical_loss_factor
_COUPLING_FEATURE = 'optomechanical_coupling'
_QUALITY_READERS = ('mechanical_bath', 'thermoelastic_damping', _COUPLING_FEATURE, MODE_ENERGY_FEATURE)
_PIEZO_QUALITY_READERS = ('mechanical_bath', _COUPLING_FEATURE, MODE_ENERGY_FEATURE)   # of a piezoelectric solid
_COMPLEX_BYTES = 16
_ENTRIES_PER_DOF = 27   # 3 x 3 neighbour nodes x 3 components (the coupled pattern; 18 without piezo)


# ---- admittance feature ----
def _apply_admittance(ctx, solver, feature_spec, values, selection):
    """AdmittanceMonitor of the feature (None when piezoelectric is off: validation errors)."""
    if not solver.piezoelectric:
        return None
    return AdmittanceMonitor(feature_spec.name, values['electrode'], values['fit_frequency_min'],
                             values['fit_frequency_max'], values['load_impedance'])


def _admittance_result(session, solver, monitor, feature_spec, options):
    if monitor is None:
        raise ValueError(f"admittance '{feature_spec.name}': piezoelectric is off, so there is no electrode")
    electrode = driven_electrode(monitor, solver.electrodes, solver.system.label)
    # solid_mechanics_3d has no thickness setting: its charges are in C, so Y is in S (depth factor 1); the triangle
    # solid's electrode_depth: whole rings are in C too
    depth = getattr(solver, 'electrode_depth', getattr(solver, 'thickness', 1.0))
    return admittance_result(monitor, electrode, solver.frequency_points, depth)


ADMITTANCE_FEATURE = FeatureType(
    'admittance', 'Admittance', 'monitor', None, result_kind='xy',
    params=(Param('electrode', 'str', '', label='Electrode',
                  help='Driven electrode feature (connection voltage, voltage != 0) whose Y is reported; empty = the '
                       'only such electrode (error when several).',
                  tip='Name of the electrode feature that drives the resonator. Empty takes the only electrode with a '
                      'voltage other than 0.'),
            Param('fit_frequency_min', 'float', None, label='Fit band start', unit='Hz', min=0.0, optional=True,
                  help='Fit band start; empty = the lowest solved frequency. Bracket one resonance / antiresonance pair '
                       '(other modes bias the fit).',
                  tip='Lowest frequency used to fit the equivalent circuit; empty uses the whole sweep.'),
            Param('fit_frequency_max', 'float', None, label='Fit band stop', unit='Hz', min=0.0, optional=True,
                  help='Fit band stop; empty = the highest solved frequency.',
                  tip='Highest frequency used to fit the equivalent circuit; empty uses the whole sweep.'),
            Param('load_impedance', 'float', 50.0, label='Load impedance', unit='Ohm', min=0.0, min_exclusive=True,
                  help='Resistive load Z of the external circuit for the extras kappa_e and omega_C0_Z; needs 3D or '
                       'the 2D thickness setting (else NaN).',
                  tip='Resistance of the circuit the resonator is connected to, for the external coupling rate. '
                      'Usually 50 ohm.')),
    summary='Electrical admittance of a piezoelectric resonator versus frequency, with its equivalent circuit '
            '(Butterworth-Van Dyke) fitted. Needs a frequency response study.',
    description="frequency_response study, piezoelectric only. Result 'xy' versus frequency [Hz] of Y = I / V = j "
                'omega Q / V of the driven electrode (Q from the discrete Gauss law of D, dielectric loss included): '
                f"series {', '.join(ADMITTANCE_SERIES)} (|Y|, Re Y, Im Y in S/m per m of depth, S with the 2D "
                'thickness setting, axisymmetric or in 3D; phase deg; bvd_abs = |Y| of the fit, NaN without one). '
                'Extras (derived values: operation last): the Butterworth-Van Dyke fit Y = j omega C0 (1 - j '
                'tan_delta_0) + 1 / (R1 + j omega L1 + 1 / (j omega C1)) over the fit band (least squares on the '
                'relative complex residual, started at f_s = the max-|Y| sample, f_p = the min-|Y| sample above it): '
                f"{', '.join(FIT_KEYS)} (f_s "
                '= 1 / (2 pi sqrt(L1 C1)), f_p = f_s sqrt(1 + C1 / C0) the lossless antiresonance, k_eff2 = (f_p^2 - '
                'f_s^2) / f_p^2 = C1 / (C0 + C1), Q_s = 2 pi f_s L1 / R1, f_peak / f_dip the sampled max / min of |Y|, '
                'fit_error the rms relative residual), kappa_e = load_impedance / L1 [rad/s] (the coupling rate into a '
                'resistive load in series with the motional branch; internal R1 / L1 = 2 pi f_s / Q_s), omega_C0_Z = 2 '
                'pi f_s C0 load_impedance (kappa_e valid while it is << 1; both NaN per m of depth, kappa_e_warning), '
                'load_impedance, bvd_units, electrode. An electrode cut by a Symmetry plane counts whole; where the '
                'plane holds phi = 0 (odd potential) V is against it, and Y between the electrode and its image is '
                'half of this. Under 6 band points or no peak with a dip above it: fit values '
                'NaN, fit_warning says why. One resonance per band, resolved with a step well below f_s / Q_s.',
    apply=_apply_admittance, result=_admittance_result, result_studies=(FREQUENCY_RESPONSE_STUDY,))


# ---- validation (CPU) ----
def _selected_properties(vctx):
    """[(material name, merged properties)] of the selected spec materials that merge (others are reported at the
    material)."""
    return [(material.name, properties) for material, properties, _ in merged_materials(vctx)
            if material.selection and properties is not None]


def anisotropy_issues(vctx, physics_spec, settings_values, path, guided):
    """Per selected material with c_ij entries: an error for guided modes (isotropic only) and, axisymmetric, for a
    non-zero c16 / c26 / c36 (plain numbers); an info naming the entries read."""
    issues = []
    for name, properties in _selected_properties(vctx):
        entries = [key for key in STIFFNESS_TENSOR_ARRAYS if properties.get(key) is not None]
        if not entries:
            continue
        material_path = ('material', name)
        if guided:
            issues.append(Issue('error', material_path, f"material '{name}' sets c_ij entries ({', '.join(entries)}): "
                                                        'guided (2.5D) modes of solid_mechanics are isotropic only '
                                                        '(youngs_modulus / poisson_ratio)'))
            continue
        shear = [key for key in SHEAR_COUPLING_ARRAYS
                 if evaluates_to(properties.get(key), vctx.parameters, lambda value: value != 0.0)]
        if is_axisymmetric(settings_values) and shear:
            issues.append(Issue('error', material_path, f"material '{name}' sets {', '.join(shear)} != 0: an "
                                                        'axisymmetric solid_mechanics takes orthotropic c_ij only'))
            continue
        issues.append(Issue('info', material_path, f"material '{name}': {physics_spec.name} reads the anisotropic "
                                                   f"stiffness entries {', '.join(entries)} (unset ones: the isotropic "
                                                   'value of youngs_modulus / poisson_ratio)'))
    return issues


def frequency_response_issues(vctx, physics_spec, settings_values, path, thermal_strain_coupling):
    """Admittance features (error without piezoelectric or naming no voltage electrode, warning outside the study);
    in the frequency_response study: generalized plane strain (error), rho of the solid materials (errors); an info for
    loss entries outside it."""
    issues = []
    piezoelectric = bool(settings_values.get('piezoelectric'))
    voltage_electrodes = set()
    for feature in physics_spec.features:
        if feature.enabled and feature.type in ('electrode', 'electrode_domain'):
            connection = (feature.params or {}).get('connection', 'voltage') if isinstance(feature.params, dict) \
                else 'voltage'
            if connection == 'voltage':
                voltage_electrodes.add(feature.name)
    for feature in physics_spec.features:
        if not (feature.enabled and feature.type == ADMITTANCE_FEATURE.name):
            continue
        feature_issue_path = feature_path(physics_spec, feature)
        if not piezoelectric:
            issues.append(Issue('error', feature_issue_path, 'an admittance needs the piezoelectric setting on (it '
                                                             'reads the charge of an electrode)'))
        electrode = (feature.params or {}).get('electrode', '') if isinstance(feature.params, dict) else ''
        if piezoelectric and electrode and electrode not in voltage_electrodes:
            issues.append(Issue('error', feature_issue_path, f"admittance electrode '{electrode}' is no enabled "
                                                             'Electrode / Electrode (domain) feature with connection '
                                                             f"voltage of {physics_spec.name}; voltage electrodes: "
                                                             f"{', '.join(sorted(voltage_electrodes)) or 'none'}"))
    if vctx.study_type == FREQUENCY_RESPONSE_STUDY:
        if settings_values.get('out_of_plane') == 'generalized_plane_strain' and not is_axisymmetric(settings_values):
            issues.append(Issue('error', path, 'generalized plane strain has no frequency response (the uniform eps_zz '
                                               'carries no mass): use plane_strain or plane_stress'))
        issues.extend(modal_study_issues(vctx, physics_spec, path, (FREQUENCY_RESPONSE_STUDY,),
                                         thermal_strain_coupling, tensor=True, prestress_info=False,
                                         fluid=mixed_formulation(vctx, settings_values)))
        settings = vctx.spec.study.settings if isinstance(vctx.spec.study.settings, dict) else {}
        if piezoelectric and settings.get('sweep_method') == 'modal':
            issues.append(Issue('error', path, "sweep_method 'modal' needs a purely elastic pencil (the electrodes "
                                               "couple a massless potential): use sweep_method 'adaptive'"))
    else:
        set_losses = {name for _, properties in _selected_properties(vctx) for name in LOSS_ARRAYS
                      if properties.get(name) is not None}
        if LOSS_ARRAYS[0] in set_losses:
            reason = _unread_loss_factor(vctx, physics_spec, piezoelectric)
            if reason:
                issues.append(Issue('info', path, f'{LOSS_ARRAYS[0]} plays no part here: {reason}'))
        if LOSS_ARRAYS[1] in set_losses:
            reason = ('only a piezoelectric solid reads it' if not piezoelectric
                      else _unread_loss_factor(vctx, physics_spec, piezoelectric))
            if reason:
                issues.append(Issue('info', path, f'{LOSS_ARRAYS[1]} plays no part here: {reason}'))
    return issues


def _unread_loss_factor(vctx, physics_spec, piezoelectric) -> str:
    """Why a study other than frequency_response does not read mechanical_loss_factor ('': it does): the eigen pencils
    of the element solids take K (1 + j eta), the undamped modes of a rectangular mesh and of a piezoelectric solid
    (also dielectric_loss_tangent) get their Q from it afterwards (bath, mode_energy, thermoelastic.mode_damping), a
    solid moving with a film its damping in time."""
    study, solid_3d = vctx.study_type, vctx.spec.dimensions == 3
    features = {feature.type for feature in physics_spec.features if feature.enabled}
    if study == TIME_DEPENDENT_STUDY and moves_with_a_film(vctx, physics_spec):
        return ''
    if study not in MODAL_STUDIES:
        return f'the {study} study solves the solid without its losses'
    if study in OPTOMECHANICAL_STUDIES and _COUPLING_FEATURE not in features:
        return f'the {study} study solves no vibrations of a solid without an {_COUPLING_FEATURE} feature'
    if piezoelectric:   # the modes are lossless, their Q reads the losses (mode_energy.material_inverse_q)
        return '' if features & set(_PIEZO_QUALITY_READERS) else (
            f'the {study} study solves the vibration modes of a piezoelectric solid without its losses. Add a '
            f'{MODE_ENERGY_FEATURE} feature, which gives their quality factor (a {FREQUENCY_RESPONSE_STUDY} study '
            'reads '
            'the losses too)')
    if on_triangles(vctx, physics_spec) or on_tetrahedra(vctx, physics_spec):
        return ''
    if not solid_3d and features & set(_QUALITY_READERS):
        return ''
    return ('the vibration modes of a rectangular mesh are solved without their losses'
            + (': use a tetrahedron mesh' if solid_3d else
               ': use a triangle mesh, or add a mechanical_bath feature, which takes their quality factor from it'))


# ---- memory estimate (CPU) ----
def frequency_response_host_items(dofs, fill, complex_factor=True):
    """Host items of one frequency of the frequency response on `dofs` unknowns (2 or 3 per node): the float64 K /
    loss / M copies,
    the complex total and reduced operators and the SuperLU factor (fill: its counted FactorFill; complex_factor False:
    a lossless pencil without a resistive load, HarmonicSystem's real factor)."""
    entries = _ENTRIES_PER_DOF * dofs
    real_entry, complex_entry = FLOAT64_BYTES + INT32_BYTES, _COMPLEX_BYTES + INT32_BYTES
    return (('frequency response host K, loss, M (float64 CSR)', 3 * real_entry * entries),
            ('frequency response complex operator copies', 3 * complex_entry * entries),
            (f"frequency response {'complex' if complex_factor else 'real'} SuperLU L + U (counted fill)",
             superlu_host_bytes(fill.entries, dofs, entries, complex_factor)),
            ('frequency response solution vectors (complex)', 4 * _COMPLEX_BYTES * dofs))
