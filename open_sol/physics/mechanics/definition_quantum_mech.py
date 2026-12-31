"""Model-layer definition of the quantum features of the solids: mechanical_bath (quality factor, bath temperature and
thermal occupation of the vibration modes; the bath stage of the quantum_noise study) and feedback_cooling (cold
damping of one vibration mode from a quantum_readout); validation, apply, result and memory estimate (their Params and
table helpers live in model.definition_quantum). Registered by definition.py (2D tensor and triangle meshes) and
definition3d.py (tetrahedra). No cupy at module level."""
from ...core.constants import TETRAHEDRON_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...model.definition_quantum import (BATH_COLUMNS, BATH_PARAMS, BATH_WEIGHTINGS, COOLING_COLUMNS,
                                         FEEDBACK_COOLING_FEATURE, FEEDBACK_PARAMS, FEEDBACK_SERIES, HEAT_COLUMNS,
                                         LIT_BATH_SERIES, MECHANICAL_BATH_FEATURE, PHOTON_BATH_PARAM, QUALITY_SOURCES,
                                         TEMPERATURE_FIELD, TEMPERATURE_PHYSICS_PARAM, QuantumFeatureRecord, attach,
                                         bath_table, record_result)
from ...model.schema import (FREE_MESH_KINDS, QUANTUM_NOISE_STUDY, STATIONARY_STUDY, FeatureType, Issue, feature_path,
                             resolve_values)
from .definition_common import MODAL_STUDIES, solid_study

_COUPLING_FEATURE = 'optomechanical_coupling'   # = definition_optomechanics._FEATURE
_MODAL_STUDIES_TEXT = ' / '.join(MODAL_STUDIES)
# mode-weight host floats per quadrature point (coordinates, weight, temperature, strains, scratch) and points per
# unknown of the solid (2 x 2 Gauss per cell; degree 2 x order rules per element): a heuristic, uncalibrated
_FLOATS_PER_POINT = 24
_POINTS_PER_UNKNOWN = 4


def _owning_physics(spec, feature_spec):
    """PhysicsSpec holding feature_spec (identity); RuntimeError when none does."""
    for physics in spec.physics:
        if any(feature is feature_spec for feature in physics.features):
            return physics
    raise RuntimeError(f"feature '{feature_spec.name}' belongs to no physics of the model")


class MechanicalBathRuntime:
    """Runtime of one mechanical_bath feature: its QuantumFeatureRecord (attached to the solver's quantum_features;
    the quantum_noise bath stage fills record.result) and, in the other modal studies, the table of the last eigen-solve
    (computed on the first result read, kept while that solve is the solver's)."""

    def __init__(self, record):
        self.record = record
        self._kept = None   # (eigen_solve, table)

    def table(self, session, solver) -> dict:
        solve = getattr(solver, 'eigen_solve', None)
        if self._kept is not None and self._kept[0] is solve:
            return self._kept[1]
        table = bath_table(session, solver, self.record)
        self._kept = (solve, table)
        return table


def _apply_mechanical_bath(ctx, solver, feature_spec, values, selection):
    physics_spec = _owning_physics(ctx.spec, feature_spec)
    plain = {name: (list(value) if isinstance(value, (list, tuple)) else value) for name, value in values.items()}
    return MechanicalBathRuntime(attach(solver, QuantumFeatureRecord(feature_spec.name, MECHANICAL_BATH_FEATURE,
                                                                     physics_spec.name, plain)))


def _mechanical_bath_result(session, solver, runtime, feature_spec, options):
    if session.spec.study.type == QUANTUM_NOISE_STUDY:
        return record_result(runtime.record, 'the mechanical bath table is filled by the quantum_noise bath stage')
    return runtime.table(session, solver)


def _temperature_physics_issues(vctx, path, physics_spec, name):
    """The temperature physics is another physics whose type outputs the absolute temperature field and runs
    stationary (the background stage solves it before the modes)."""
    if name == physics_spec.name:
        return [Issue('error', path, f"temperature_physics names '{name}' itself: name a heat physics")]
    other = next((physics for physics in vctx.spec.physics if physics.name == name), None)
    if other is None:   # reported by the generic ref check
        return []
    try:
        other_type = vctx.registry.physics_type(other.type)
    except KeyError:   # reported at that physics
        return []
    issues = []
    if not any(info.name == TEMPERATURE_FIELD for info in other_type.output_fields):
        issues.append(Issue('error', path, f"temperature_physics '{name}' is a {other.type} physics without an "
                                           f"absolute temperature field '{TEMPERATURE_FIELD}': name a heat physics"))
    if STATIONARY_STUDY not in other_type.supported_studies:
        issues.append(Issue('error', path, f"temperature_physics '{name}' ({other.type}) has no {STATIONARY_STUDY} "
                                           'solve: the bath reads it as a background physics'))
    return issues


def _validate_mechanical_bath(vctx, physics_spec, feature_spec, values):
    """Warning when the solid gets no eigen-solve; errors in quantum_noise for a solid without an enabled
    optomechanical_coupling (it would not be eigen-solved there) or one the study does not solve, for a temperature
    physics that cannot give T and, with temperature_physics, for guided or piezoelectric modes; an info when both a
    bath_temperature and a temperature_physics are given."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    study = solid_study(vctx.spec, physics_spec.name)
    model_study = vctx.spec.study.type
    if model_study == QUANTUM_NOISE_STUDY:
        coupled = any(feature.enabled and feature.type == _COUPLING_FEATURE for feature in physics_spec.features)
        if not coupled:
            issues.append(Issue('error', path, f'in a {QUANTUM_NOISE_STUDY} study a mechanical_bath needs an enabled '
                                               f'{_COUPLING_FEATURE} on the same solid or film: only those with one are '
                                               'eigen-solved (the others run as background physics)'))
        if study != QUANTUM_NOISE_STUDY:
            issues.append(Issue('error', path, f"the {QUANTUM_NOISE_STUDY} study does not solve '{physics_spec.name}' "
                                               '(StudySpec.solved_physics leaves it out): its modes get no bath'))
    elif study not in MODAL_STUDIES:
        issues.append(Issue('warning', path, f'mechanical_bath is evaluated only after an {_MODAL_STUDIES_TEXT} '
                                             f'eigen-solve of this physics (it runs {study}): its result will be '
                                             'missing'))
    temperature_physics = values.get(TEMPERATURE_PHYSICS_PARAM)
    if values.get(PHOTON_BATH_PARAM):
        from ...model.quantum_seam import photon_bath_problem   # loads the quantum package
        problem = photon_bath_problem(values[PHOTON_BATH_PARAM])
        if not problem and int(values['n_modes']) != 1:
            problem = ('holds for one vibration mode (occupations differ with the frequency): set n_modes 1 and give '
                       'each mode its own mechanical_bath')
        if not problem and temperature_physics:
            problem = f"gives the bath in the light, and temperature_physics '{temperature_physics}' too: keep one"
        if problem:
            issues.append(Issue('error', path, f'{PHOTON_BATH_PARAM}: {problem}'))
        elif model_study != QUANTUM_NOISE_STUDY:
            issues.append(Issue('info', path, f'{PHOTON_BATH_PARAM} is read by the {QUANTUM_NOISE_STUDY} study only '
                                              '(it needs the photon number of a cavity_drive)'))
    if temperature_physics:
        issues.extend(_temperature_physics_issues(vctx, path, physics_spec, temperature_physics))
        try:
            settings = resolve_values(vctx.registry.physics_type(physics_spec.type).settings,
                                      physics_spec.settings if isinstance(physics_spec.settings, dict) else {},
                                      vctx.parameters)
        except (KeyError, ValueError, TypeError):   # reported at the physics
            settings = {}
        refused = [text for name, text, on in (
                       ('piezoelectric', 'a piezoelectric solid', bool(settings.get('piezoelectric'))),
                       # axial_wavenumber 0.0 is a guided setting (0.0 == False would hide it)
                       ('axial_wavenumber', 'guided (2.5D) modes (axial_wavenumber)',
                        settings.get('axial_wavenumber') is not None))
                   if on]
        if refused:
            issues.append(Issue('error', path, f"the mode-weighted bath temperature (temperature_physics) does not "
                                               f"model {', '.join(refused)}: set bath_temperature instead"))
        if isinstance(feature_spec.params, dict) and 'bath_temperature' in feature_spec.params:
            issues.append(Issue('info', path, f"bath_temperature is ignored: the bath temperature comes from "
                                              f"'{temperature_physics}' ({values['weighting']}-weighted)"))
    return issues


def _mechanical_bath_memory(values, n_selected_cells, mesh):
    """Host items of one mode-weighted temperature read (heuristic, uncalibrated): the quadrature points, weights and
    strains of one mode at a time over the solid's unknowns."""
    kind = mesh.kind
    unknowns = int(mesh.n_nodes) + int(mesh.n_edges) if kind in FREE_MESH_KINDS else int(mesh.n_cells)
    if kind == TETRAHEDRON_MESH:
        unknowns *= 2   # more quadrature points per element in 3D
    return MemoryEstimate.from_items(host_items=(
        ('mechanical bath mode weights (quadrature points, weights, strains, temperatures; heuristic)',
         _FLOATS_PER_POINT * _POINTS_PER_UNKNOWN * FLOAT64_BYTES * unknowns),))


def mechanical_bath_feature(grids, where_text):
    """The mechanical_bath FeatureType on the mesh kinds grids; where_text names them for the description."""
    return FeatureType(
        MECHANICAL_BATH_FEATURE, 'Mechanical bath', 'monitor', None, params=BATH_PARAMS, result_kind='table',
        summary='Lists the quality factor, bath temperature and thermal phonon number of vibration modes: the heat '
                'bath the quantum noise study couples each mode to.',
        description=(
            f'The thermal bath of vibration modes first_mode .. first_mode + n_modes - 1 of the last eigen-solve, '
            f'{where_text}. Q in this order: quality_factor (> 0), the q_total of the thermoelastic_damping feature an '
            "optomechanical_coupling names (quality_from), the damped pencil's Q (mechanical_loss_factor, elastic "
            'PML; tensor meshes: the loss factor perturbatively, u^H (eta K) u / u^H K u; piezoelectric: mechanical '
            'and '
            'dielectric losses to first order; tetrahedra: + squeeze-film '
            "gas; mode_energy splits the material part by material), the coupling's mechanical_quality_factor; none "
            "fails the run naming the mode. Bath temperature: "
            f"bath_temperature, or with temperature_physics the mean of that heat physics' {TEMPERATURE_FIELD} (same "
            f"mesh, a background stationary solve) weighted by the mode's {' / '.join(BATH_WEIGHTINGS)} energy "
            'density at quadrature points of the solid (2 x 2 Gauss per tensor cell, degree 2 x order per element; '
            'PML excluded; axisymmetric whole rings). n_th = 1 / expm1(hbar Omega / (k_B T)). Result '
            f"'table', one row per mode: {', '.join(BATH_COLUMNS)} (damping_rate Omega / (2 pi Q), "
            'thermal_decoherence_rate n_th Omega / (2 pi Q), qf_product Q f, all Hz) with extras quality_sources '
            f"({' / '.join(QUALITY_SOURCES)}) and temperature_sources ('value' or the heat physics) per row, "
            'bath_model, weighting, temperature_physics. eigenfrequency / optomechanics: evaluated at the first '
            'result read; quantum_noise: by its bath stage (the solid needs an optomechanical_coupling there), '
            'which hands the modes with their g0 to the quantum stages; with a cavity_drive the drive stage appends '
            f"the columns {', '.join(COOLING_COLUMNS)} at the main detuning (g0, coupling_rate g / 2 pi, "
            'optical_damping, optical_spring in Hz; occupation the steady state, occupation_rates the rate equation, '
            'occupation_limit the back-action limit (inf where the light heats), sideband_asymmetry n / (n + 1); NaN '
            'for a mode not coupled to the driven resonance, with a note), and where absorbed light heats and pushes '
            f"the vibrations {', '.join(name for name, _ in HEAT_COLUMNS)} (cavity_drive). With {PHOTON_BATH_PARAM} "
            "the "
            'drive, readout, feedback and transducer take the measured bath at their photon number (the columns '
            f"{', '.join(name for name, _ in LIT_BATH_SERIES)} at the main detuning; the columns before the drive's "
            "stay "
            'those without light). Not modelled with '
            'temperature_physics: '
            'guided and piezoelectric modes.'),
        apply=_apply_mechanical_bath, result=_mechanical_bath_result, validate=_validate_mechanical_bath,
        memory_estimate=_mechanical_bath_memory, grids=grids)


# ---- feedback_cooling: cold damping of one vibration mode from a quantum_readout (quantum_noise study) ----
def _apply_feedback_cooling(ctx, solver, feature_spec, values, selection):
    physics_spec = _owning_physics(ctx.spec, feature_spec)
    plain = {name: (list(value) if isinstance(value, (list, tuple)) else value) for name, value in values.items()}
    return attach(solver, QuantumFeatureRecord(feature_spec.name, FEEDBACK_COOLING_FEATURE, physics_spec.name, plain))


def _feedback_cooling_result(session, solver, record, feature_spec, options):
    return record_result(record, f'the feedback cooling is solved by the {QUANTUM_NOISE_STUDY} study (with a '
                                 'cavity_drive and a quantum_readout)')


def _validate_feedback_cooling(vctx, physics_spec, feature_spec, values):
    """Warning outside quantum_noise; there, errors without an enabled optomechanical_coupling or mechanical_bath on
    this solid (the drive / readout relations are checked by the study)."""
    path = feature_path(physics_spec, feature_spec)
    if vctx.spec.study.type != QUANTUM_NOISE_STUDY:
        return [Issue('warning', path, f'feedback_cooling is solved only by the {QUANTUM_NOISE_STUDY} study (this '
                                       f'model runs {vctx.spec.study.type}): its result will be missing')]
    issues = []
    for feature_type, why in ((_COUPLING_FEATURE, 'the coupling to the driven light'),
                              (MECHANICAL_BATH_FEATURE, 'the quality factor and bath temperature of the mode')):
        if not any(feature.enabled and feature.type == feature_type for feature in physics_spec.features):
            issues.append(Issue('error', path, f'feedback_cooling needs an enabled {feature_type} on this solid '
                                               f'({why})'))
    return issues


_FEEDBACK_DESCRIPTION = (
    'Cold-damping feedback in the quantum_noise study: the homodyne photocurrent of a quantum_readout (readout; its '
    'port, quadrature_angle and detection_efficiency) at the main detuning of the cavity_drive passes a derivative '
    'low-pass filter (corner filter_bandwidth, 0 = 30 x the mechanical frequency) and pushes back on vibration mode '
    'mechanical_mode of this solid with feedback damping Gamma_fb (the closed loop is solved as one linear system, '
    'state augmented by the filter; the realised damping is read from its eigenvalue). The mode needs a '
    'mechanical_bath row and a g0 row of the coupling to the driven resonance. Result \'xy\' vs feedback damping '
    f"[Hz, log axes]: {', '.join(name for name, _unit in FEEDBACK_SERIES)} (occupation = steady state of the closed "
    'loop; occupation_rotating_wave = the rotating-wave closed form with the backaction heating A_+ and the efficiency '
    'eta kappa_port / kappa, the optical damping folded into Gamma_m: exact at zero detuning; realised_damping [Hz]; '
    'conditional_occupation = the occupation of the state conditioned on the same record, the best any filter '
    'reaches: a constant line). Extras: optimal_damping [Hz] and minimum_occupation (bounded search in log Gamma_fb '
    'between the smallest and largest damping), optimum_at_edge (true: widen the range), optimal_damping_rotating_wave '
    '[Hz], minimum_occupation_rotating_wave, conditional_occupation and its rotating-wave value, measurement_limit '
    '(1 / sqrt(eta_eff) - 1) / 2, efficiency eta_eff, backaction_rate A_+ [1/s], filter_bandwidth [Hz], '
    'readout, mechanical_mode, uncertainty_margin, notes. A readout quadrature that carries the motion more than 60 '
    'degrees out of phase runs with a warning stating the share of the feedback damping that still damps (the rest '
    'shifts the frequency; read realised_damping; 90 deg = phase at zero detuning is the quadrature that carries the '
    'position). The run fails when the quadrature does not carry the motion at all (zero transduction) or a feedback '
    'damping makes the loop unstable.')


def feedback_cooling_feature(grids):
    """The feedback_cooling FeatureType on the mesh kinds grids (no field data: the quantum_noise study's numbers)."""
    return FeatureType(
        FEEDBACK_COOLING_FEATURE, 'Feedback cooling', 'monitor', None, params=FEEDBACK_PARAMS, result_kind='xy',
        summary='Cools one vibration further by measuring its motion with the light and pushing back against its '
                'velocity: the vibration energy reached for each feedback strength, the best strength and the limit '
                'set by the measurement. For the quantum noise study.',
        description=_FEEDBACK_DESCRIPTION, apply=_apply_feedback_cooling, result=_feedback_cooling_result,
        validate=_validate_feedback_cooling, grids=grids)
