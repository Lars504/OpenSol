"""Quantum-facing features of the EM types, one block per feature: 'loss_budget' (decay-rate budget of each optical
resonance: absorption, ports, radiation; em_fdfd_ez / _hz on tensor grids, em_fdfd_bor, em_modes rings),
'stored_photons' (stored energy and photons per watt of a driven em_fdfd_ez / _hz solution), 'nonlinear_mode_coupling'
(chi2 / Kerr vacuum coupling rates between solved em_fdfd_ez / _hz resonances, parametric threshold) and
'squeezing_transfer' (squeezed light through a driven em_fdfd_ez / _hz structure), 'cavity_drive' / 'quantum_readout'
(laser drive and homodyne detection of a resonance for the quantum_noise study) and 'parametric_source' (squeezed light
of a chi2 or Kerr resonance below threshold, em_fdfd_ez / _hz)."""
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import C0, FREE_MESH_KINDS, TRIANGLE_MESH
from ...core.memory_estimate import BOOL_BYTES, COMPLEX128_BYTES, FLOAT64_BYTES, INT64_BYTES, MemoryEstimate
from ...model.definition_helpers import eigen_factorization
from ...model.definition_quantum import (LOSS_BUDGET_COLUMNS, LOSS_BUDGET_FEATURE, LOSS_BUDGET_UNITS,
                                         NONLINEAR_COUPLING_FEATURE, OPTICAL_MODE_PARAM, PARTNER_MODE_PARAM,
                                         PARTNER_PHYSICS_PARAM, POWER_SERIES, STORED_PHOTONS_FEATURE,
                                         QuantumFeatureRecord, attach, record_result)
from ...model.definition_quantum import (CAVITY_DRIVE_FEATURE, COOLING_COLUMNS, DISPLACEMENT_SERIES,
                                         DRIVE_EXTERNAL_PORT, DRIVE_MODE_SERIES, DRIVE_PARAMS, DRIVE_PORT_PARAM,
                                         DRIVE_SERIES, QUANTUM_READOUT_FEATURE, READOUT_PARAMS, SCATTERING_COLUMNS,
                                         HEAT_COLUMNS, HEAT_SERIES, LIGHT_HEATING_FEATURE, LIT_BATH_SERIES,
                                         PHOTON_BATH_PARAM, SCATTERING_DRIVE_PARAMS,
                                         SCATTERING_HEAT_SERIES, SCATTERING_SERIES, SCATTERING_WAVE_SERIES,
                                         SIDEBAND_PARAMS, SIDEBAND_SPECTRUM_FEATURE)
from ...model.definition_quantum import (COUPLING_PARAM, PARAMETRIC_COUPLING_PROCESS, PARAMETRIC_DEGENERATE,
                                         PARAMETRIC_KERR, PARAMETRIC_KERR_PAIR, PARAMETRIC_NONDEGENERATE,
                                         PARAMETRIC_PAIR_PROCESSES, PARAMETRIC_PAIR_SERIES, PARAMETRIC_PROCESSES,
                                         PARAMETRIC_SERIES, PARAMETRIC_SOURCE_FEATURE, PUMP_INPUTS,
                                         PUMP_PARAMETER_INPUT, PUMP_POWER_INPUT, READOUT_PARAM)
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_DOMAIN_STUDY, MODE_ANALYSIS_STUDY, OPTOMECHANICAL_STUDIES,
                             QUANTUM_NOISE_STUDY, STATIONARY_STUDY, FeatureType, Issue, Param, feature_path,
                             resolve_values)
from ...solvers.arpack_shift_invert import MIXED_FACTORIZATIONS
from .definition_common import BOTH_GRIDS, eigen_solved
from .fdfd_ports import HarmonicModeMonitor, ModeSourcePhasor
from .nonlinear_coupling import (CHI2_DEGENERATE, CHI2_NONDEGENERATE, CHI2_PROCESSES, IDLER_MODE_PARAM, KERR,
                                 KLEINMAN_TOLERANCE, MODE_FIELD_BYTES, MODE_FIELD_PHASE, PROCESSES,
                                 NonlinearModeCoupling, kleinman_asymmetry)
from .nonlinear_overlap import VOIGT_NAMES, voigt_tensor
from .resonance_budget import (LOSS_BUDGET_PORT_PHASE, LOSS_BUDGET_TOLERANCE, NO_MATERIAL_REGION,
                               PORT_OVERCOUNT_TOLERANCE, PORT_REFLECTION_WARNING, TARGET_OFFSET_WARNING,
                               photons_per_watt)

MODE_MONITOR_FEATURE = 'mode_monitor'   # the em_fdfd_ez / _hz feature a loss_budget port names
_BUDGET_VECTORS = 12                    # complex128 temporaries per unknown inside pencil_budget (one resonance)
_PORT_FIELDS = 5                        # complex128 full-grid arrays per resonance in the port step (field, 2 x 2
                                        # face fields)
# feature types whose em_fdfd_ez / _hz apply requests the loss budget (so the eigen solve skips the E2 polish:
# skips_rayleigh_polish); a new requester joins
BUDGET_REQUEST_FEATURES = (LOSS_BUDGET_FEATURE, CAVITY_DRIVE_FEATURE, QUANTUM_READOUT_FEATURE,
                           PARAMETRIC_SOURCE_FEATURE)


# ---- shared: the budget table ----
def _rate_hz(value):
    """rad/s -> Hz of a finite rate (ValueError naming it otherwise)."""
    if not math.isfinite(value):
        raise ValueError(f'loss budget: non-finite rate {value!r} rad/s')
    return value / (2.0 * math.pi)


def _quality(omega_real, rate):
    """Re(omega) / rate (inf for a zero rate: that channel does not lose energy)."""
    return math.inf if rate == 0.0 else omega_real / rate


def budget_table(budgets, extra_columns=()) -> dict:
    """'table' of resonance_budget dicts (one row each, LOSS_BUDGET_COLUMNS, then linewidth:<port> and escape:<port>
    per port, absorption:<region> per region and extra_columns ((budget key, unit), ...)); extras ports, regions,
    target_offset (per row), notes, budget_tolerance, port_overcount_tolerance. A budget with 'q_limit' (mark_bound):
    q_factor is that lower bound ('lower_bounds' {'q_factor': rows from 0}), the efficiencies are NaN."""
    ports = list(budgets[0]['kappa_ports']) if budgets else []
    regions = list(budgets[0]['kappa_regions']) if budgets else []
    columns = list(LOSS_BUDGET_COLUMNS) + [f'linewidth:{name}' for name in ports] + [f'escape:{name}' for name in ports]
    columns += [f'absorption:{name}' for name in regions] + [key for key, _ in extra_columns]
    units = (list(LOSS_BUDGET_UNITS) + ['Hz'] * len(ports) + ['1'] * len(ports) + ['Hz'] * len(regions)
             + [unit for _, unit in extra_columns])
    rows, notes = [], []
    for budget in budgets:
        if list(budget['kappa_ports']) != ports or list(budget['kappa_regions']) != regions:
            raise RuntimeError(f"loss budget: resonance {budget['resonance_number']} has other ports / regions than "
                               'the first row')
        omega_real, kappa = budget['omega'].real, budget['kappa']
        external = budget['kappa_external']
        first_port = budget['kappa_ports'][ports[0]] if ports else 0.0
        known = math.nan if 'q_limit' in budget else 1.0
        escape = known * external / kappa if kappa != 0.0 else 0.0
        row = [budget['resonance_number'], omega_real / (2.0 * math.pi), _rate_hz(kappa),
               _rate_hz(budget['kappa_absorption']), _rate_hz(budget['kappa_out']), _rate_hz(external),
               _rate_hz(budget['kappa_radiation']), budget.get('q_limit', _quality(omega_real, kappa)),
               _quality(omega_real, budget['kappa_absorption']), _quality(omega_real, budget['kappa_radiation']),
               _quality(omega_real, external), escape,
               0.0 if not first_port else math.nan if 'q_limit' in budget else photons_per_watt(
                   omega_real, kappa, first_port), budget['budget_residual']]
        row += [_rate_hz(budget['kappa_ports'][name]) for name in ports]
        row += [known * budget['kappa_ports'][name] / kappa if kappa != 0.0 else 0.0 for name in ports]
        row += [_rate_hz(budget['kappa_regions'][name]) for name in regions]
        row += [budget[key] for key, _ in extra_columns]
        rows.append(row)
        notes.extend(budget['notes'])
    bounds = [row for row, budget in enumerate(budgets) if 'q_limit' in budget]
    return {'kind': 'table', 'columns': columns, 'units': units, 'rows': rows, 'ports': ports, 'regions': regions,
            'target_offset': [budget['target_offset'] for budget in budgets], 'notes': notes,
            'budget_tolerance': LOSS_BUDGET_TOLERANCE, 'port_overcount_tolerance': PORT_OVERCOUNT_TOLERANCE,
            **({'lower_bounds': {'q_factor': bounds}} if bounds else {})}


def _owning_physics(spec, feature_spec):
    """PhysicsSpec holding feature_spec (identity); RuntimeError when none does."""
    for physics in spec.physics:
        if any(feature is feature_spec for feature in physics.features):
            return physics
    raise RuntimeError(f"feature '{feature_spec.name}' belongs to no physics of the model")


def _record(solver, physics_spec, feature_spec, kind, values):
    """Attach the feature's QuantumFeatureRecord (plain values) to the solver -> the record."""
    plain = {name: (list(value) if isinstance(value, (list, tuple)) else value) for name, value in values.items()}
    return attach(solver, QuantumFeatureRecord(feature_spec.name, kind, physics_spec.name, plain))


def _counted_budgets(solver, values, count):
    """[solver.loss_budget(k)] for k = 1 .. count, at most max_resonances of them (0 = all)."""
    limit = int(values.get('max_resonances') or 0)
    count = count if limit == 0 else min(count, limit)
    return [solver.loss_budget(number) for number in range(1, count + 1)]


def _eigen_count(solver):
    """Resonances of the last eigen solve; ValueError before one."""
    if solver.eigen_solve is None:
        raise ValueError('not solved yet: the loss budget needs an eigenfrequency study (or the optical solve of an '
                         'optomechanics / quantum_noise study)')
    return len(solver.eigen_solve.resonances)


def _eigen_result(session, solver, record, feature_spec, options):
    return budget_table(_counted_budgets(solver, record.values, _eigen_count(solver)))


def _bor_result(session, solver, record, feature_spec, options):
    return budget_table(_counted_budgets(solver, record.values, _eigen_count(solver)),
                        extra_columns=(('azimuthal_order', '1'),))


def _modes_result(session, solver, record, feature_spec, options):
    """Rows of the guided modes (evanescent ones, |power| < 1e-3 W, carry no ring resonance: skipped with a note)."""
    if solver.solved_omega is None:
        raise ValueError('not solved yet: the ring loss budget needs a mode solve (mode_analysis, or the optical solve '
                         'of an optomechanics / quantum_noise study)')
    limit = int(record.values.get('max_resonances') or 0)
    numbers = range(1, (len(solver.modes) if limit == 0 else min(limit, len(solver.modes))) + 1)
    guided = [number for number in numbers if abs(solver.modes[number - 1].power) >= 1e-3]
    table = budget_table([solver.loss_budget(number) for number in guided])
    skipped = [number for number in numbers if number not in guided]
    if skipped:
        table['notes'].append(f"modes {', '.join(map(str, skipped))} are evanescent (no guided power): no ring rows")
    return table


def _eigen_study_issues(vctx, physics_spec, feature_spec):
    """Warning when an optomechanics / quantum_noise study does not eigen-solve the physics; info for a mixed eigen
    factorization (vector accuracy ~1e-6: budget_residual ~1e-6 x 2 Q)."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if vctx.study_type in OPTOMECHANICAL_STUDIES and not eigen_solved(vctx.spec, physics_spec.name):
        issues.append(Issue('warning', path, f"loss_budget is filled only by an {EIGENFREQUENCY_STUDY} study or as the "
                                             f"optical physics of an {' / '.join(OPTOMECHANICAL_STUDIES)} study (this "
                                             f'model runs {vctx.study_type}): its result will be missing'))
    factorization = eigen_factorization(vctx.solvers(physics_spec))
    if factorization in MIXED_FACTORIZATIONS:
        issues.append(Issue('info', path, f"eigen factorization '{factorization}' stops the eigenvectors at ~1e-6: "
                                          'the budget_residual of a resonance grows to ~1e-6 x 2 Q (above the 1e-3 '
                                          'check from Q ~ 500, a run warning above 0.1); a double factorization '
                                          'converges them to round-off'))
    return issues


_MAX_RESONANCES_PARAM = Param(
    'max_resonances', 'int', 0, label='Rows', unit='1', min=0,
    help='Resonances (modes) tabulated, nearest the target first; 0 = every one the solve found.',
    tip='How many resonances the table lists, nearest the target wavelength first.\n\n0 lists every one found.')
_BUDGET_TERMS_TEXT = (
    "Result 'table', one row per resonance (solver_hooks.LossBudgetSolver.loss_budget(k) gives the same numbers in "
    'rad/s): resonance_number, frequency = Re(omega) / (2 pi) [Hz], linewidth = kappa / (2 pi) [Hz] with kappa = 2 '
    'Im(omega) the ENERGY decay rate (full width at half maximum; = 2 x frequency_imag of resonance_table, Q = '
    'frequency / linewidth), split into linewidth_absorption (material loss: Im eps, Im mu, conducting sheets; gain '
    'gives a negative value) + linewidth_out (energy leaving the window: into the PML or through the walls); '
    'linewidth_out = linewidth_ports + linewidth_radiation. q_factor, q_absorption, q_radiation, q_external = '
    'frequency / the matching linewidth (inf for a zero one; q_factor beyond the accuracy of the solve: a lower bound, '
    'shown as > value, and the efficiencies nan); escape_efficiency = linewidth_ports / linewidth; '
    'photons_per_watt = kappa_ex / (hbar omega (kappa / 2)^2) [1/W] on resonance through the first port (0 without '
    f'ports); budget_residual = |kappa - sum of the parts| / kappa (checked <= {LOSS_BUDGET_TOLERANCE:g} by the '
    "conservation check 'resonance_loss_budget')")


# ---- loss_budget: em_fdfd_ez / em_fdfd_hz ----
_FDFD_LOSS_BUDGET_PARAMS = (
    Param('ports', 'names', (), label='Ports',
          help='Names of enabled mode_monitor features of this physics whose out-coupling rate is split off the '
               'out-flow (rate of port p = net outgoing mode power / stored energy); empty = every enabled '
               'mode_monitor. Put each port line a few cells inside the PML edge, outside the cavity, on a single-mode '
               'guide: the guided energy between the line and the window edge counts as radiation, a line in the '
               f'cavity reads a standing wave (warning above |a_in|^2 / |a_out|^2 = {PORT_REFLECTION_WARNING:g}).',
          tip='The waveguide ports (mode monitors) whose share of the loss you want to see, for example the bus '
              'waveguide of a ring.\n\nEmpty uses every mode monitor of this physics. Place them on the guide '
              'outside the resonator, close to the absorbing layer.'),
    Param('region_breakdown', 'bool', True, label='Absorption per material',
          help="Extra columns absorption:<material> [Hz] (and absorption:'(no material)' for unpainted cells): the "
               'absorption linewidth per material region (cells painted by that material, paint order); rows of a '
               'face-coupled loss (hz eps'', conducting sheets) are attributed to the row cell, so the split is '
               'exact in sum and approximate in location within a cell of an interface.',
          tip='Also lists how much each material absorbs, to find which part of the device limits the quality '
              'factor.'),
    _MAX_RESONANCES_PARAM,
)


def _apply_fdfd_loss_budget(ctx, solver, feature_spec, values, selection):
    """Request the budget (ports by their mode_monitor order, material labels) and attach the record."""
    physics_spec = _owning_physics(ctx.spec, feature_spec)
    monitors = [feature.name for feature in physics_spec.features
                if feature.enabled and feature.type == MODE_MONITOR_FEATURE]
    names = list(values['ports']) or monitors
    unknown = [name for name in names if name not in monitors]
    if unknown:
        raise ValueError(f"loss_budget '{feature_spec.name}': ports {', '.join(unknown)} are not enabled "
                         f"{MODE_MONITOR_FEATURE} features of '{physics_spec.name}'")
    labels, region_names = None, ()
    if values['region_breakdown']:
        regions = ctx.material_regions
        labels = np.zeros(ctx.domain.materials.shape, dtype=np.int16)
        for index, region in enumerate(regions, start=1):
            if region.mask is None:
                raise RuntimeError(f"loss_budget '{feature_spec.name}': the mask of material '{region.name}' was "
                                   'released before the feature applied')
            labels[np.asarray(to_host(region.mask), dtype=bool)] = index
        region_names = (NO_MATERIAL_REGION, *(region.name for region in regions))
    solver.request_loss_budget(ports={name: monitors.index(name) for name in names},
                               mode_monitor_count=len(monitors), region_labels=labels, region_names=region_names)
    return _record(solver, physics_spec, feature_spec, LOSS_BUDGET_FEATURE, values)


def _validate_fdfd_loss_budget(vctx, physics_spec, feature_spec, values):
    """Errors for ports that are no enabled mode_monitor of this physics or repeat; the eigen study issues."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    ports = list(values.get('ports') or ())
    for name in sorted({name for name in ports if ports.count(name) > 1}):
        issues.append(Issue('error', path, f"port '{name}' is listed twice"))
    for name in dict.fromkeys(ports):
        feature = next((other for other in physics_spec.features if other.name == name), None)
        if feature is None:
            reason = f"is not a feature of '{physics_spec.name}'"
        elif feature.type != MODE_MONITOR_FEATURE:
            reason = f'is a {feature.type}, not a {MODE_MONITOR_FEATURE}'
        elif not feature.enabled:
            reason = 'is disabled'
        else:
            continue
        issues.append(Issue('error', path, f"port '{name}' {reason}: ports name enabled {MODE_MONITOR_FEATURE} "
                                           f"features of '{physics_spec.name}'"))
    return issues + _eigen_study_issues(vctx, physics_spec, feature_spec)


def _fdfd_loss_budget_memory(values, n_selected_cells, mesh):
    """Host: the pencil_budget temporaries of one resonance and the kept int16 material labels; run backend
    transient: the port step's resonance field and face fields (phase LOSS_BUDGET_PORT_PHASE)."""
    cells = int(mesh.n_cells)
    labels = 2 * cells if values.get('region_breakdown', True) else 0
    if mesh.kind == TRIANGLE_MESH:   # one complex K_e, M_e per element (and their temporaries); no device fields
        return MemoryEstimate.from_items(
            host_items=(('loss budget element integrals', _BUDGET_VECTORS * COMPLEX128_BYTES * cells),
                        ('loss budget material labels', labels)), build_extra=BOOL_BYTES * cells)
    return MemoryEstimate.from_items(
        host_items=(('loss budget vectors', _BUDGET_VECTORS * COMPLEX128_BYTES * cells),
                    ('loss budget material labels', labels)),
        transient_items=((LOSS_BUDGET_PORT_PHASE, 'loss budget port fields', _PORT_FIELDS * COMPLEX128_BYTES * cells),),
        build_extra=BOOL_BYTES * cells)


_FDFD_LOSS_BUDGET_DESCRIPTION = (
    'Decay-rate budget of every resonance of the eigen solve (eigenfrequency study, or the optical solve of an '
    'optomechanics / quantum_noise study; the quantum_noise study reads it for kappa and kappa_ex). From the exact '
    'identity of the eigen pencil on the interior window rows (resonance_budget header): absorption (Im of the cell '
    'mass eps or mu, and the lossy part of the operator: face weights, conducting sheets) + out-flow through the faces '
    'leaving the window = kappa, every term computed, so the sum is checked against the solved decay rate. Ports: the '
    'resonance field and its face fields (curl rescaled from the target to the complex resonance omega) projected on '
    'each port mode solved at the target (net outgoing mode power / stored energy U = eps0 / 2 Re sum eps |E_z|^2 dA '
    f"(hz: mu0 / 2 ... |H_z|^2)); radiation = out-flow minus ports. {_BUDGET_TERMS_TEXT}. Extras: ports, regions, "
    f'target_offset per row (|omega_t - Re omega| / Re omega: port modes are solved at the target, run warning above '
    f'{TARGET_OFFSET_WARNING:g}), notes, budget_tolerance, port_overcount_tolerance (radiation below -'
    f'{PORT_OVERCOUNT_TOLERANCE:g} x out-flow fails the conservation check: ports over-count). The eigen solve skips '
    'the E2 Rayleigh polish while a budget is requested (ARPACK to the eigen node tolerance: more Arnoldi restarts) '
    'because the budget error is ~ vector error x 2 Q; a resonance with budget_residual above 0.1 is a run warning. '
    'On a triangles mesh the terms are element integrals of the same identity (absorption inside the window, out-flow '
    '= what the PML ring takes) and the ports read the resonance over their strip.')
_FDFD_LOSS_BUDGET_SUMMARY = (
    'Splits the loss of each resonance into its causes: light absorbed in the materials, light leaving through each '
    'waveguide port and light radiated away. The parts add up to the linewidth of the resonance, which the table '
    'checks; it also gives the share escaping into the ports and the photons stored per watt sent in.')


def fdfd_loss_budget_feature():
    """FeatureType 'loss_budget' of em_fdfd_ez / em_fdfd_hz (tensor and triangle meshes)."""
    return FeatureType(LOSS_BUDGET_FEATURE, 'Loss budget', 'monitor', None, params=_FDFD_LOSS_BUDGET_PARAMS,
                       result_kind='table', description=_FDFD_LOSS_BUDGET_DESCRIPTION,
                       summary=_FDFD_LOSS_BUDGET_SUMMARY, apply=_apply_fdfd_loss_budget, result=_eigen_result,
                       validate=_validate_fdfd_loss_budget, memory_estimate=_fdfd_loss_budget_memory, grids=BOTH_GRIDS,
                       result_studies=(EIGENFREQUENCY_STUDY, *OPTOMECHANICAL_STUDIES))


# ---- loss_budget: em_fdfd_bor ----
def _apply_bor_loss_budget(ctx, solver, feature_spec, values, selection):
    physics_spec = _owning_physics(ctx.spec, feature_spec)
    solver.request_loss_budget()
    return _record(solver, physics_spec, feature_spec, LOSS_BUDGET_FEATURE, values)


def _bor_loss_budget_memory(values, n_selected_cells, mesh):
    """Host: the pencil_budget temporaries of one resonance on the three unknowns per cell."""
    return MemoryEstimate.from_items(
        host_items=(('loss budget vectors', 3 * _BUDGET_VECTORS * COMPLEX128_BYTES * int(mesh.n_cells)),))


_BOR_LOSS_BUDGET_DESCRIPTION = (
    'Decay-rate budget of every resonance of the eigen solve, per azimuthal order (eigenfrequency study, or the '
    'optical solve of an optomechanics / quantum_noise study), from the exact identity of the BOR pencil on the '
    'interior window unknowns (resonance_budget header): absorption (Im eps of the active E unknowns, lossy mu in the '
    'operator) + out-flow (into the PML: radiation; no ports on em_fdfd_bor, so linewidth_ports = 0, q_external = '
    f'inf, escape_efficiency = photons_per_watt = 0). {_BUDGET_TERMS_TEXT}; then azimuthal_order. Stored energy U = '
    'eps0 / 2 Re sum V eps |E|^2 x ring_angle(m) (2 pi at m = 0, pi for the cos(m phi) standing wave) [J]. On a '
    'triangles mesh the absorption comes from the field in the lossy material (lossy mu refused) and the out-flow is the '
    'rest of the linewidth, so budget_residual shows only an absorption above the linewidth.')


def bor_loss_budget_feature():
    """FeatureType 'loss_budget' of em_fdfd_bor (tensor and triangle meshes, no ports)."""
    return FeatureType(LOSS_BUDGET_FEATURE, 'Loss budget', 'monitor', None, params=(_MAX_RESONANCES_PARAM,),
                       result_kind='table', description=_BOR_LOSS_BUDGET_DESCRIPTION,
                       summary='Splits the loss of each resonance of the rotationally symmetric resonator into light '
                               'absorbed in the materials and light radiated away; the parts add up to the '
                               'linewidth, which the table checks.',
                       apply=_apply_bor_loss_budget, result=_bor_result, validate=_eigen_study_issues_validate,
                       memory_estimate=_bor_loss_budget_memory, grids=BOTH_GRIDS,
                       result_studies=(EIGENFREQUENCY_STUDY, *OPTOMECHANICAL_STUDIES))


def _eigen_study_issues_validate(vctx, physics_spec, feature_spec, values):
    return _eigen_study_issues(vctx, physics_spec, feature_spec)


# ---- loss_budget: em_modes (ring form) ----
_MODES_LOSS_BUDGET_PARAMS = (
    Param('external_linewidth', 'float', 0.0, label='External linewidth', unit='Hz', min=0.0,
          help='Out-coupling of the ring to its bus guide, kappa_ex / (2 pi) [Hz] (energy rate; a gap coupler is not '
               "in a cross-section): reported as port 'external' and added to the linewidth; 0 = an uncoupled ring. "
               'From a coupler simulation or a measured ring: kappa_ex = |t_c|^2 FSR x 2 pi for a power cross-coupling '
               '|t_c|^2 per round trip.',
          tip='How strongly the ring is coupled to its bus waveguide, as a linewidth in hertz.\n\n0 treats the ring as '
              'uncoupled; the cross-section alone cannot compute this coupling.'),
    _MAX_RESONANCES_PARAM,
)


def _apply_modes_loss_budget(ctx, solver, feature_spec, values, selection):
    physics_spec = _owning_physics(ctx.spec, feature_spec)
    solver.request_loss_budget(external_linewidth=values['external_linewidth'])
    return _record(solver, physics_spec, feature_spec, LOSS_BUDGET_FEATURE, values)


def _validate_modes_loss_budget(vctx, physics_spec, feature_spec, values):
    """Error without the group_index setting; warning where no study solves the modes for it."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if not physics_spec.settings.get('group_index', False):
        issues.append(Issue('error', path, 'loss_budget on em_modes needs the group index (the ring decay rate is '
                                           '-2 Im(beta) c / n_group): set group_index'))
    if vctx.study_type == FREQUENCY_DOMAIN_STUDY:
        issues.append(Issue('info', path, 'in a frequency_domain study the table shows the modes of the last solved '
                                          'wavelength'))
    elif vctx.study_type != MODE_ANALYSIS_STUDY and not eigen_solved(vctx.spec, physics_spec.name):
        issues.append(Issue('warning', path, f'loss_budget on em_modes is filled by a {MODE_ANALYSIS_STUDY} study or '
                                             'as the optical physics of an optomechanics / quantum_noise study (this '
                                             f'model runs {vctx.study_type}): its result will be missing'))
    return issues


def _modes_loss_budget_memory(values, n_selected_cells, mesh):
    """Host: the solve's ModePointMaterials (kept per solve) and the integrand temporaries."""
    return MemoryEstimate.from_items(
        host_items=(('loss budget point materials', 12 * COMPLEX128_BYTES * int(mesh.n_cells)),))


_MODES_LOSS_BUDGET_DESCRIPTION = (
    'Ring form of the decay-rate budget of each cross-section mode (a ring resonator made of this guide, bend from '
    'the bend settings): kappa_0 = -2 Im(beta) c / Re(n_group) (energy decay of the circulating light; needs '
    'group_index), absorption from the power theorem Im(beta_abs) = omega eps0 sum Im(eps) |E|^2 dA / (4 P) over the '
    'E points outside the PML (mirror images counted), radiation (bend leakage into the PML) = kappa_0 - absorption, '
    "external = the external_linewidth param (port 'external'); kappa = kappa_0 + external. budget_residual is 0 by "
    f'construction (no independent check). {_BUDGET_TERMS_TEXT}. frequency is the solve frequency; the ring length '
    'does not enter (rates per round trip / round-trip time).')


def modes_loss_budget_feature():
    """FeatureType 'loss_budget' of em_modes (ring form; tensor grids)."""
    return FeatureType(LOSS_BUDGET_FEATURE, 'Loss budget (ring)', 'monitor', None, params=_MODES_LOSS_BUDGET_PARAMS,
                       result_kind='table', description=_MODES_LOSS_BUDGET_DESCRIPTION,
                       summary='Linewidth and quality factor of a ring resonator built from this waveguide, split '
                               'into material absorption, bend radiation and the coupling to the bus waveguide you '
                               'enter.',
                       apply=_apply_modes_loss_budget, result=_modes_result, validate=_validate_modes_loss_budget,
                       memory_estimate=_modes_loss_budget_memory)


# ---- stored_photons: em_fdfd_ez / em_fdfd_hz (tensor grids), driven solves ----
_STORED_PHOTONS_DESCRIPTION = (
    "Stored energy of each driven solve in the selected domains (window cells only, PML excluded). Result 'xy' vs "
    'ascending wavelength [m]: series stored_energy U = 1/4 sum (eps0 Re(eps) |E|^2 + mu0 Re(mu) |H|^2) dA [J/m] '
    '(out-of-plane field at the cell centres, each in-plane face field on the cell it is the hi face of) and, when '
    'exactly one mode_source drives the physics, photons_per_watt = U / (hbar omega P_source) [1/W] (per-length U and '
    'P: the 2D ratio is the photon number per watt of a 3D device of any height); else that series is omitted and '
    "the extra 'note' says why. Extras frequency [Hz], wavelength [m]. Cross-check of loss_budget's photons_per_watt: "
    'a frequency_domain sweep across the resonance peaks at kappa_ex / (hbar omega (kappa / 2)^2).')


def _apply_stored_photons(ctx, solver, feature_spec, values, selection):
    cells = np.asarray(to_host(ctx.domain_mask(selection.entities)), dtype=bool)
    return solver.add_stored_energy_monitor(cells, label=f"stored_photons '{feature_spec.name}'")


def _stored_photons_result(session, solver, monitor, feature_spec, options):
    return monitor.result()


def _validate_stored_photons(vctx, physics_spec, feature_spec, values):
    """Warning outside driven studies; info without exactly one mode_source (no photons_per_watt)."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if vctx.study_type not in (FREQUENCY_DOMAIN_STUDY, STATIONARY_STUDY):
        issues.append(Issue('warning', path, f'stored_photons records driven solves ({FREQUENCY_DOMAIN_STUDY} or '
                                             f'{STATIONARY_STUDY}; this model runs {vctx.study_type}): its result may '
                                             'be missing'))
    sources = [feature for feature in physics_spec.features if feature.enabled and feature.type == 'mode_source']
    if len(sources) != 1:
        issues.append(Issue('info', path, f'{len(sources)} enabled mode_source features: photons_per_watt needs '
                                          'exactly one (its power is the input power); only stored_energy is given'))
    return issues


def _stored_photons_memory(values, n_selected_cells, mesh):
    """Device: the selected cells' flat indices; host: indices, areas and one record's gathered fields."""
    cells = int(n_selected_cells)
    return MemoryEstimate.from_items(items=(('stored energy cell indices', INT64_BYTES * cells),),
                                     host_items=(('stored energy cells', (INT64_BYTES + FLOAT64_BYTES
                                                                          + 3 * COMPLEX128_BYTES) * cells),),
                                     build_extra=BOOL_BYTES * int(mesh.n_cells))


def stored_photons_feature():
    """FeatureType 'stored_photons' of em_fdfd_ez / em_fdfd_hz (tensor grids)."""
    return FeatureType(STORED_PHOTONS_FEATURE, 'Stored photons', 'monitor', 'domain', result_kind='xy',
                       description=_STORED_PHOTONS_DESCRIPTION,
                       summary='Energy stored in the selected region for each wavelength of a driven simulation and, '
                               'with one mode source, how many photons it holds per watt sent in.',
                       apply=_apply_stored_photons, result=_stored_photons_result, validate=_validate_stored_photons,
                       memory_estimate=_stored_photons_memory)


# ---- cavity_drive / quantum_readout: em_fdfd_ez / _hz (tensor grids), em_fdfd_bor, em_modes (rings) ----
# Both request the loss budget of the solve (the drive / detected port among its ports) at apply, so the quantum_noise
# drive stage reads kappa and the port rates without a loss_budget feature; the records are filled by that study.
DRIVE_KINDS = ('fdfd', 'bor', 'modes')   # cavity_drive_feature / quantum_readout_feature: the physics family
_DRIVE_LABELS = {'fdfd': 'em_fdfd_ez / em_fdfd_hz', 'bor': 'em_fdfd_bor', 'modes': 'em_modes (ring form)'}
_FDFD_DRIVE_PORT_PARAM = Param(
    DRIVE_PORT_PARAM, 'str', '', label='Port',
    help='Name of the enabled mode_monitor of this physics through which the laser enters (its solved out-coupling '
         f"rate is kappa_ex); empty = an external port '{DRIVE_EXTERNAL_PORT}' of rate external_linewidth (> 0 "
         'required) added to the solved linewidth (a coupler outside the window).',
    tip='The waveguide port (mode monitor) through which the laser reaches the resonator. Leave empty and give the '
        'coupling linewidth for a coupler that is not part of the simulation.')
_FDFD_READOUT_PORT_PARAM = Param(
    DRIVE_PORT_PARAM, 'str', '', label='Port',
    help='Name of the enabled mode_monitor whose outgoing light is detected (its rate is requested in the loss '
         'budget); empty = the drive port.',
    tip='The waveguide port whose light is measured. Leave empty to measure the light going back out of the drive '
        'port.')
_DRIVE_DESCRIPTION = (
    'Laser drive of one optical resonance (optical_mode) for the quantum_noise study (other studies leave the result '
    'empty). Decay rates from the loss budget the feature requests before the solve ({ports}), overridden by '
    'linewidth / external_linewidth [Hz]: kappa = the solved total with the drive port taken at external_linewidth; a '
    'linewidth override replaces the total; the rest of kappa beyond the ports is internal loss (undetected). The '
    'drive stage linearises the cavity about its classical steady state (static radiation-pressure pull included, '
    "lowest-photon branch) with every vibration mode coupled to this resonance (the optomechanical_coupling naming "
    'this physics and optical_mode; each such solid or superfluid film needs a mechanical_bath) '
    "and solves the steady state per detuning (loop over detunings only). Result 'xy' vs detuning [Hz] (main detuning "
    "and detuning_scan, ascending): "
    f"{', '.join(f'{name} [{unit}]' for name, unit in DRIVE_SERIES)}, then per coupled vibration mode a series "
    f"'<name>:<solid>:<mode>' of {', '.join(name for name, _unit in DRIVE_MODE_SERIES)} (rates g / 2 pi, optical "
    'damping (exact: the drift eigenvalue minus the bare one) and spring [Hz]; occupation = steady state, '
    'occupation_rates = the rate equation (Gamma_m n_th + A_+) / (Gamma_m + A_- - A_+), occupation_limit = the '
    'back-action limit A_+ / (A_- - A_+), inf where the light heats). Extras: main_detuning, frequency, linewidth, '
    'external_linewidth [Hz], escape_efficiency, power [W], port, detuning_reference, input_state, sources, '
    'mechanical_modes, uncertainty_margin (least symplectic eigenvalue - 1/2, checked >= 0 by the conservation check '
    "'quantum_uncertainty'), commutator_residual ('quantum_commutator'), notes. The mechanical_bath tables get the "
    f"columns {', '.join(COOLING_COLUMNS)} at the main detuning (sideband_asymmetry = n / (n + 1)). Detuning sign: "
    'negative = red = cooling. An unstable detuning (blue side above the parametric instability) fails the run naming '
    'it. One cavity_drive per model. '
    f'Where the coupled physics has {LIGHT_HEATING_FEATURE}, the heat of the absorbed light also pushes its '
    'vibrations: '
    'optical_damping, optical_spring and the occupations are then those of radiation pressure and heat together, and '
    f"behind all other series come, per mode, {', '.join(f'{name} [{unit}]' for name, unit in HEAT_SERIES)}: the part "
    'of the damping (> 0 damps, < 0 amplifies) and of the frequency shift that the heat makes, the quanta that the '
    'random arrival of the absorbed photons adds (a part of occupation), and how far the resonance swings to either '
    'side once a vibration has grown by itself into a steady oscillation (0: it does not grow; nan: two grow, or no '
    'steady amplitude). A detuning with a growing vibration then stays in the result, its occupations nan. '
    f"The bath tables get {', '.join(name for name, _ in HEAT_COLUMNS)} behind their other columns. A mechanical_bath "
    f"with a {PHOTON_BATH_PARAM} adds {', '.join(f'{name} [{unit}]' for name, unit in LIT_BATH_SERIES)} per mode: its "
    'measured bath at the photon number of each detuning, which the occupations are calculated with. The steady '
    'heating '
    'also shifts the resonance; it is not in the working point, so detuning_reference must be effective. Refused with '
    'this heat: squeezed light, readout, feedback and transducer. Without the feature the heat is left out, which the '
    'run says (a warning for a superfluid film on a resonance that absorbs). '
    f"Where the laser power goes [W], series {', '.join(name for name, _unit in POWER_SERIES)}, a channel of rate "
    'kappa_j taking hbar omega_laser kappa_j x photon number: power_returned leaves by the drive port, power_lost is '
    'absorbed and radiated (kappa minus the ports); these two and power_other_ports add up to power. Only light at '
    'the laser frequency is counted, not the small share that vibrations shift. '
    'power_absorbed = the material absorption of the loss budget (Im eps, conducting sheets) of the solved linewidth; '
    'it is 0 for a material without loss. A linewidth override does not say what its loss is: power_absorbed is then '
    'missing (absorbed_power_unknown says why, a derived value that names it is not found) and power_lost is its upper '
    'limit. '
    'The value at the main detuning is also main_power_absorbed, main_power_lost, ... To heat a heat model with it: a '
    "derived value of source '<physics>.<this feature>', expression main_power_absorbed, operation last, gives the "
    'watts; in the heat model (a run of its own) a heat_source on the absorbing part takes Q = watts / volume of that '
    'part, entered as a parameter. This spreads the heat evenly; with several absorbing materials split it by the '
    "columns absorption:<material> of a loss_budget (em_fdfd types).")
_SCATTERING_DESCRIPTION = (
    ' Film waves that turn the light around (a superfluid_film_axisymmetric of twice the azimuthal order, its '
    'optomechanical_coupling with scattering counter_propagating, a mechanical_bath): H = hbar g a+^dagger a- (b + '
    "b'^dagger) + h.c. The laser drives a+, which runs around the axis counter-clockwise like exp(-j M phi); "
    'backward_power drives a- too, mode_splitting couples the two by a fixed roughness. The wave b WITH the laser is '
    "amplified and sends light back below the laser frequency (red), the wave b' AGAINST it is damped and sends light "
    'back above it (blue), at every detuning; without a flow in the film both have one frequency, with vortices or a '
    "persistent_current the partner is solved in the reversed flow. For the other direction of the laser reverse the "
    f"quantum numbers. Series photon_number, {', '.join(name for name, _ in SCATTERING_SERIES)}, then per wave "
    f"'<name>_with:<film>:<mode>' and '<name>_against:<film>:<mode>' of "
    f"{', '.join(name for name, _ in SCATTERING_WAVE_SERIES)} (sideband_rate: "
    f'photons / s that the wave sends back out of the port). threshold_power [W]: the laser power at which the first '
    'wave grows by itself (Brillouin lasing; backward_power in proportion); above it the main detuning fails the run, '
    'a point of detuning_scan is nan. turned_share: photons in the sidebands / of the laser, must stay << 1. The bath '
    f"tables get {SCATTERING_COLUMNS[0][0]} .. {SCATTERING_COLUMNS[-1][0]}. With {LIGHT_HEATING_FEATURE} on the film "
    'the heat of the absorbed light pushes the waves too: '
    f"{' and '.join(name for name, _ in SCATTERING_HEAT_SERIES)} [Hz] of every wave come behind all other series and "
    'columns, light from one side on an unsplit resonance only. The baths act as rotating_wave whatever '
    f'bath_model says (running waves; error 1 / Q). wave_splitting couples b and b\' by an uneven rim, hbar K '
    f'(b^dagger b\' + '
    'h.c.), K = half of it: both waves then hold both lines (mechanical_modes: lines [[frequency, linewidth], ..] '
    '[Hz]), each sends '
    'light back at two distances; occupation, sideband_rate and threshold_power are those of the coupled pair, '
    'optical_damping '
    'and optical_spring those of the wave on an even rim. input_state coherent and detuning_reference effective only; '
    'not '
    'together with dispersive couplings to the same resonance.')
_SIDEBAND_DESCRIPTION = (
    'Spectrum of the light that film waves turn around (quantum_noise study, the cavity_drive on this physics with an '
    'optomechanical_coupling of scattering counter_propagating), leaving through the port at the main detuning. Result '
    "'xy' vs distance from the laser [Hz] (the study frequencies; unless they are a typed list, points that resolve "
    'the line of every wave are added): backward_red and backward_blue = photons per second and hertz below and above '
    'the laser frequency (without the laser line; vacuum gives 0), with _power in W/Hz and with _noise = 1 + '
    'detection_efficiency x flux, the noise of the beat with a strong second laser in units of its shot noise; '
    'forward_* with backward_power or mode_splitting (else the light that goes on has shot noise only). backward_red '
    'is the wave that runs with the laser, backward_blue the one against it: a flow in the film moves them to '
    'different distances. Extra sidebands: per line {physics, mode, wave (with / against), direction, side, distance '
    '[Hz], linewidth [Hz], rate [photons / s], height [photons / s / Hz], height_power [W/Hz]}; also photon_number, '
    'detuning [Hz], uncertainty_margin, commutator_residual, output_commutator_error, notes. With wave_splitting each '
    'wave has '
    'two lines per side, which share its rate.')
_READOUT_DESCRIPTION = (
    'Homodyne detection of the light leaving a port of the driven resonance ({ports}) in the quantum_noise study, at '
    'the main detuning of the cavity_drive (on the same physics). Result \'xy\' vs analysis frequency [Hz] (the '
    'study frequencies): output_noise (quadrature fixed: at quadrature_angle; optimal: the minimum over the angle) '
    '[shot-noise units, 1 = vacuum: eta 2 u^T S u + 1 - eta, S the symmetrised two-sided output spectrum], '
    'output_noise_db; with optimal also output_noise_max (anti-squeezed) and optimal_angle [deg, (-90, 90], from the '
    'output carrier amplitude quadrature]. With a coupled vibration mode the displacement budget at quadrature_angle '
    'of mechanical_mode (the other modes left out) [m^2/Hz, one-sided symmetrised]: '
    f"{', '.join(name for name, _unit in DISPLACEMENT_SERIES)} (total = the measured noise referred to motion = the "
    'sum of the parts; sql = 2 hbar |chi_eff|, chi_eff with the optical spring and damping; '
    'imprecision x backaction >= sql^2 / 4, equality for a lossless phase readout at zero detuning). Extras: '
    'quadrature, quadrature_angle [deg], detection_efficiency, port, detuning [Hz], photon_number, carrier_phase '
    '[deg], mechanical_mode, uncertainty_margin, commutator_residual, output_commutator_error (None with a Brownian '
    'bath), notes. Optical only (no solid) it gives the shot noise of a coherent drive and the cavity-filtered '
    'squeezing of a squeezed one. Heterodyne detection is not modelled.')
_PORTS_TEXT = {'fdfd': 'port = an enabled mode_monitor, or empty for an external port of rate external_linewidth',
               'bor': f"no ports on em_fdfd_bor: the external port '{DRIVE_EXTERNAL_PORT}' of rate external_linewidth "
                      '(> 0 required)',
               'modes': f"ring form: the bus port '{DRIVE_EXTERNAL_PORT}' of rate external_linewidth (here or in a "
                        'loss_budget of this physics) added to the ring linewidth; needs group_index'}


def _mode_monitors(physics_spec) -> list:
    """Names of the enabled mode_monitor features of a physics (their order = the solver's monitor order)."""
    return [feature.name for feature in physics_spec.features
            if feature.enabled and feature.type == MODE_MONITOR_FEATURE]


def _request_drive_budget(kind, solver, physics_spec, feature_spec, port, external_linewidth=0.0):
    """Request the loss budget with the named port (fdfd: a mode_monitor; '' = none) before the solve."""
    if kind == 'fdfd':
        monitors = _mode_monitors(physics_spec)
        if port and port not in monitors:
            raise ValueError(f"{feature_spec.type} '{feature_spec.name}': port '{port}' is not an enabled "
                             f"{MODE_MONITOR_FEATURE} of '{physics_spec.name}' (enabled: "
                             f"{', '.join(monitors) or 'none'})")
        solver.request_loss_budget(ports={port: monitors.index(port)} if port else None,
                                   mode_monitor_count=len(monitors))
    elif kind == 'bor':
        solver.request_loss_budget()
    else:
        solver.request_loss_budget(external_linewidth=external_linewidth)


def _drive_apply(kind):
    def apply(ctx, solver, feature_spec, values, selection):
        physics_spec = _owning_physics(ctx.spec, feature_spec)
        _request_drive_budget(kind, solver, physics_spec, feature_spec, values.get(DRIVE_PORT_PARAM) or '',
                              values['external_linewidth'])
        return _record(solver, physics_spec, feature_spec, CAVITY_DRIVE_FEATURE, values)
    return apply


def _readout_apply(kind):
    def apply(ctx, solver, feature_spec, values, selection):
        physics_spec = _owning_physics(ctx.spec, feature_spec)
        _request_drive_budget(kind, solver, physics_spec, feature_spec, values.get(DRIVE_PORT_PARAM) or '')
        return _record(solver, physics_spec, feature_spec, QUANTUM_READOUT_FEATURE, values)
    return apply


def _drive_result(session, solver, record, feature_spec, options):
    return record_result(record, f'the cavity drive is solved by the {QUANTUM_NOISE_STUDY} study')


def _readout_result(session, solver, record, feature_spec, options):
    return record_result(record, f'the quantum readout is solved by the {QUANTUM_NOISE_STUDY} study (with a '
                                 f'{CAVITY_DRIVE_FEATURE})')


def _sideband_apply(ctx, solver, feature_spec, values, selection):
    return _record(solver, _owning_physics(ctx.spec, feature_spec), feature_spec, SIDEBAND_SPECTRUM_FEATURE, values)


def _sideband_result(session, solver, record, feature_spec, options):
    return record_result(record, f'the sidebands are solved by the {QUANTUM_NOISE_STUDY} study (with a '
                                 f'{CAVITY_DRIVE_FEATURE})')


def _sideband_validate(vctx, physics_spec, feature_spec, values):
    return _quantum_study_issues(vctx, feature_path(physics_spec, feature_spec), SIDEBAND_SPECTRUM_FEATURE)


def _quantum_study_issues(vctx, path, kind):
    """Warning outside the quantum_noise study (the result stays empty)."""
    if vctx.study_type == QUANTUM_NOISE_STUDY:
        return []
    return [Issue('warning', path, f'{kind} is solved only by the {QUANTUM_NOISE_STUDY} study (this model runs '
                                   f'{vctx.study_type}): its result will be missing')]


def _port_issues(kind, physics_spec, path, port):
    """fdfd: error for a port that is not an enabled mode_monitor of the physics."""
    if kind != 'fdfd' or not port:
        return []
    monitors = _mode_monitors(physics_spec)
    if port in monitors:
        return []
    return [Issue('error', path, f"port '{port}' is not an enabled {MODE_MONITOR_FEATURE} of '{physics_spec.name}' "
                                 f"(enabled: {', '.join(monitors) or 'none'})")]


def _ring_external_given(vctx, physics_spec) -> bool:
    """em_modes: an enabled loss_budget of the physics with external_linewidth > 0 (or not a plain number: an
    expression, checked at the run)."""
    for feature in physics_spec.features:
        if feature.enabled and feature.type == LOSS_BUDGET_FEATURE and isinstance(feature.params, dict):
            raw = feature.params.get('external_linewidth', 0.0)
            if not isinstance(raw, (int, float)) or isinstance(raw, bool) or raw > 0.0:
                return True
    return False


def _ring_external_conflicts(vctx, physics_spec, path, external) -> list:
    """em_modes drive with external_linewidth > 0: an error per enabled loss_budget of the physics whose resolved
    external_linewidth is > 0 and differs (the solver keeps one bus rate: request_loss_budget raises at the build)."""
    issues = []
    for feature in physics_spec.features:
        if not (feature.enabled and feature.type == LOSS_BUDGET_FEATURE and isinstance(feature.params, dict)):
            continue
        values = vctx.values(_MODES_LOSS_BUDGET_PARAMS, feature.params)   # None: reported by the param checks
        other = None if values is None else values['external_linewidth']
        if other and other != external:
            issues.append(Issue('error', path, f"external_linewidth {external:g} Hz differs from {other:g} Hz of "
                                               f"loss_budget '{feature.name}' on this physics: the ring has one bus "
                                               'coupling (set it in one of them, or the same value in both)'))
    return issues


def _drive_validate(kind):
    def validate(vctx, physics_spec, feature_spec, values):
        """Study warning; port rules; an external rate where no port is solved (rings: one bus rate, agreeing with a
        loss_budget's); linewidth order; squeezing order."""
        path = feature_path(physics_spec, feature_spec)
        issues = _quantum_study_issues(vctx, path, CAVITY_DRIVE_FEATURE)
        port = values.get(DRIVE_PORT_PARAM) or ''
        issues += _port_issues(kind, physics_spec, path, port)
        linewidth, external = values['linewidth'], values['external_linewidth']
        if external <= 0.0:
            if kind == 'bor' or (kind == 'fdfd' and not port):
                issues.append(Issue('error', path, f"no solved port: set external_linewidth > 0 (the external port "
                                                   f"'{DRIVE_EXTERNAL_PORT}' the laser enters)"
                                                   + (' or name a mode_monitor port' if kind == 'fdfd' else '')))
            elif kind == 'modes' and not _ring_external_given(vctx, physics_spec):
                issues.append(Issue('error', path, 'the ring has no bus coupling: set external_linewidth > 0 here or '
                                                   'in a loss_budget of this physics'))
        elif kind == 'modes':
            issues += _ring_external_conflicts(vctx, physics_spec, path, external)
        if kind == 'modes' and not physics_spec.settings.get('group_index', False):
            issues.append(Issue('error', path, 'cavity_drive on em_modes needs the group index (the ring decay rate '
                                               'is -2 Im(beta) c / n_group): set group_index'))
        if linewidth > 0.0 and external > linewidth:
            issues.append(Issue('error', path, f'external_linewidth {external:g} Hz exceeds linewidth {linewidth:g} '
                                               'Hz'))
        if values['input_state'] == 'squeezed' and 0.0 < values['antisqueezing_db'] < values['squeezing_db']:
            issues.append(Issue('error', path, f"antisqueezing_db {values['antisqueezing_db']:g} below squeezing_db "
                                               f"{values['squeezing_db']:g}: the input state would violate the "
                                               'uncertainty relation'))
        return issues
    return validate


def _readout_validate(kind):
    def validate(vctx, physics_spec, feature_spec, values):
        """Study warning; port rules (the drive / mode relations are checked by the quantum_noise study)."""
        path = feature_path(physics_spec, feature_spec)
        return (_quantum_study_issues(vctx, path, QUANTUM_READOUT_FEATURE)
                + _port_issues(kind, physics_spec, path, values.get(DRIVE_PORT_PARAM) or ''))
    return validate


def _drive_memory(kind):
    """The loss budget the drive requests (fdfd without the per-material labels); counted again beside a loss_budget
    feature of the same physics (an over-estimate)."""
    if kind == 'fdfd':
        return lambda values, n_selected_cells, mesh: _fdfd_loss_budget_memory({'region_breakdown': False},
                                                                                n_selected_cells, mesh)
    return _bor_loss_budget_memory if kind == 'bor' else _modes_loss_budget_memory


def _drive_grids(kind) -> dict:
    """FeatureType.grids of a drive / readout: em_fdfd_bor also on triangles (FEMBORPhysics.loss_budget)."""
    return {'grids': BOTH_GRIDS} if kind == 'bor' else {}


def cavity_drive_feature(kind):
    """FeatureType 'cavity_drive' of an EM family (DRIVE_KINDS: 'fdfd' em_fdfd_ez / _hz on tensor grids, 'bor',
    'modes')."""
    params = (((_FDFD_DRIVE_PORT_PARAM,) if kind == 'fdfd' else ()) + DRIVE_PARAMS
              + (SCATTERING_DRIVE_PARAMS if kind == 'bor' else ()))
    return FeatureType(CAVITY_DRIVE_FEATURE, 'Cavity drive', 'monitor', None, params=params, result_kind='xy',
                       description=(_DRIVE_DESCRIPTION.format(ports=_PORTS_TEXT[kind])
                                    + (_SCATTERING_DESCRIPTION if kind == 'bor' else '')),
                       summary='A laser drives one light resonance: the stored photons, how strongly the light pushes '
                               'on the vibrations, how much it cools (red detuning) or heats (blue) them and the '
                               'lowest vibration energy reached, for each laser detuning. For the quantum noise study.',
                       apply=_drive_apply(kind), result=_drive_result, validate=_drive_validate(kind),
                       memory_estimate=_drive_memory(kind), **_drive_grids(kind))


def sideband_spectrum_feature():
    """FeatureType 'sideband_spectrum' of em_fdfd_bor."""
    return FeatureType(SIDEBAND_SPECTRUM_FEATURE, 'Sidebands of turned light', 'monitor', None, params=SIDEBAND_PARAMS,
                       result_kind='xy', description=_SIDEBAND_DESCRIPTION,
                       summary='Shows the light that waves on a helium film send back towards the laser: one line '
                               'below the laser frequency from the wave that runs with the light, one above it from '
                               'the wave that runs against it. For the quantum noise study.',
                       apply=_sideband_apply, result=_sideband_result, validate=_sideband_validate, grids=BOTH_GRIDS)


def quantum_readout_feature(kind):
    """FeatureType 'quantum_readout' of an EM family (DRIVE_KINDS)."""
    params = ((_FDFD_READOUT_PORT_PARAM,) if kind == 'fdfd' else ()) + READOUT_PARAMS
    return FeatureType(QUANTUM_READOUT_FEATURE, 'Quantum readout', 'monitor', None, params=params, result_kind='xy',
                       description=_READOUT_DESCRIPTION.format(ports=_PORTS_TEXT[kind]),
                       summary='Measures the light leaving the driven resonance: its noise compared with an ideal '
                               'laser (below 1 means squeezed light) and, with a vibrating structure, how precisely '
                               'its motion is measured against the standard quantum limit. For the quantum noise '
                               'study.',
                       apply=_readout_apply(kind), result=_readout_result, validate=_readout_validate(kind),
                       memory_estimate=_drive_memory(kind), **_drive_grids(kind))


# ---- nonlinear_mode_coupling: em_fdfd_ez / em_fdfd_hz (tensor grids), eigen solves ----
_FDFD_TYPES = ('em_fdfd_ez', 'em_fdfd_hz')   # the types the feature is registered on (its partner must be one)
_CHI2_VISIBLE = (('process', CHI2_PROCESSES),)
_IDLER_VISIBLE = (('process', (CHI2_NONDEGENERATE, KERR)),)
_KERR_VISIBLE = (('process', (KERR,)),)
_PARTNER_WAVELENGTH_WARNING = 0.05   # chi2: |partner wavelength / (own / 2) - 1| above this: warning
_LINEWIDTH_TIP_END = '\n\n0 takes it from the eigen solve.'
_NONLINEAR_COUPLING_PARAMS = (
    Param('process', 'choice', CHI2_DEGENERATE, label='Process', choices=PROCESSES,
          choice_labels=((CHI2_DEGENERATE, 'Second order, degenerate (SHG / squeezing)'),
                         (CHI2_NONDEGENERATE, 'Second order, signal and idler'),
                         (KERR, 'Kerr (third order)')),
          help='chi2_degenerate: H = hbar g (a_p a_s^dag^2 + h.c.), pump p = partner_mode of partner_physics, signal '
               's = optical_mode of this physics (second-harmonic generation, degenerate parametric oscillator). '
               'chi2_nondegenerate: H = hbar g (a_p a_s^dag a_i^dag + h.c.) with the idler i = idler_mode of this '
               'physics. kerr: self-Kerr K of optical_mode (H = (hbar K / 2) a^dag^2 a^2), with partner_mode > 0 also '
               'its self-Kerr and the cross-Kerr K_12 (H = hbar K_12 n_1 n_2), with idler_mode > 0 also the '
               'four-wave-mixing g (H = hbar g (a_p^2 a_s^dag a_i^dag + h.c.), pump = optical_mode, signal = '
               'partner_mode, idler = idler_mode); Kerr reads this physics only.',
          tip='Which nonlinear process couples the resonances.\n\n'
              '- Second order, degenerate: a pump resonance at about twice the frequency (in another physics at half '
              'the wavelength) and one resonance of this physics: frequency doubling and squeezing.\n'
              '- Second order, signal and idler: the pump splits into two resonances of this physics.\n'
              '- Kerr: the intensity-dependent index shifts this resonance (and couples it to others of this '
              'physics).'),
    Param(OPTICAL_MODE_PARAM, 'int', 1, label='Mode', unit='1', min=1,
          help='Resonance number (1-based, as resonance_table: nearest the target first) of this physics: the chi2 '
               'signal (the fundamental), the Kerr mode or the four-wave-mixing pump.',
          tip='Which resonance of this physics, counted from the one nearest its wavelength setting (1).'),
    Param(PARTNER_PHYSICS_PARAM, 'ref', None, label='Pump physics', ref_kind='physics', optional=True,
          visible_if=_CHI2_VISIBLE,
          help='chi2: another em_fdfd_ez / em_fdfd_hz physics on the same mesh holding the pump resonance (its '
               'wavelength setting near half of this one: a warning beyond '
               f'{_PARTNER_WAVELENGTH_WARNING:.0%}); it is eigen-solved too. Required for chi2, empty for kerr.',
          tip='The second light physics, set to about half this wavelength, that holds the pump resonance.'),
    Param(PARTNER_MODE_PARAM, 'int', 1, label='Partner mode', unit='1', min=0,
          help='chi2: the pump resonance number of partner_physics (>= 1). kerr: a second resonance of this physics '
               'for its self-Kerr and the cross-Kerr (0 = none; not optical_mode).',
          tip='Second order: which resonance of the pump physics.\n\nKerr: a second resonance of this physics for '
              'the cross coupling, 0 for none.'),
    Param(IDLER_MODE_PARAM, 'int', 0, label='Idler mode', unit='1', min=0, visible_if=_IDLER_VISIBLE,
          help='chi2_nondegenerate: the idler resonance of this physics (>= 1, not optical_mode). kerr: the '
               'four-wave-mixing idler (0 = none; needs partner_mode as the signal).',
          tip='The resonance that takes the other half of each split pump photon (0 = none for Kerr).'),
    Param('length', 'float', 1e-6, label='Out-of-plane length', unit='m', min=0.0, min_exclusive=True,
          help='Height L of the 2D cavity (the field taken uniform along it): every mode stores U = U\' L, so chi2 '
               'rates scale as L^-1/2 and Kerr rates as 1 / L.',
          tip='How thick the device is out of the simulation plane; thinner devices couple more strongly.'),
    Param('n2', 'float', 0.0, label='Kerr index n2', unit='m^2/W', visible_if=_KERR_VISIBLE,
          help='Nonlinear index n2 of the selected cells at this physics\' wavelength (silicon ~4.5e-18, silicon '
               'nitride ~2.5e-19, silica ~2.6e-20 m^2/W): chi3 = (4 / 3) eps0 c n0^2 n2 with n0^2 = Re eps of each '
               'cell, isotropic tensor. Must be non-zero.',
          tip='How strongly the refractive index of the selected material grows with light intensity, in square '
              'metres per watt (silicon about 4.5e-18).'),
    # one help for all 18 (no name in it), so describe prints them as one entry
    *(Param(name, 'float', 0.0, label=name, unit='m/V', visible_if=_CHI2_VISIBLE,
            help='Voigt d_il of the selected cells in model axes (x, y in the plane, z out of it: the E_z field of '
                 'em_fdfd_ez is z): i = polarisation component, l = field pair (1, 2, 3 = x, y, z; 4 yz, 5 xz, 6 xy); '
                 '1 pm/V = 1e-12 m/V. Only the Kleinman-symmetric part enters (warning otherwise).',
            tip=f'Nonlinear coefficient {name} in metres per volt (x, y in the plane, z out of it): 1 pm/V is 1e-12.')
      for name in VOIGT_NAMES),
    Param('linewidth', 'float', 0.0, label='Linewidth', unit='Hz', min=0.0, visible_if=_CHI2_VISIBLE,
          help='kappa / (2 pi) of optical_mode (energy decay rate, full width at half maximum) for the threshold / '
               'efficiency columns; 0 = 2 Im(omega) of the eigen solve.',
          tip='Total linewidth of the resonance, for example a measured one.' + _LINEWIDTH_TIP_END),
    Param('external_linewidth', 'float', 0.0, label='External linewidth', unit='Hz', min=0.0,
          visible_if=_CHI2_VISIBLE,
          help='kappa_ex / (2 pi) of optical_mode (its port coupling) for the SHG efficiency; 0 = the port rate of a '
               'loss_budget on this physics (columns needing it are omitted without one). <= linewidth.',
          tip='The part of the linewidth due to the coupling to the input / output waveguide.\n\n0 takes it from a '
              'loss budget of this physics.'),
    Param('partner_linewidth', 'float', 0.0, label='Pump linewidth', unit='Hz', min=0.0, visible_if=_CHI2_VISIBLE,
          help='kappa / (2 pi) of the pump resonance; 0 = 2 Im(omega) of its eigen solve.',
          tip='Total linewidth of the pump resonance.' + _LINEWIDTH_TIP_END),
    Param('partner_external_linewidth', 'float', 0.0, label='Pump external linewidth', unit='Hz', min=0.0,
          visible_if=_CHI2_VISIBLE,
          help='kappa_ex / (2 pi) of the pump resonance (the port the pump enters / the harmonic leaves); 0 = the '
               'port rate of a loss_budget on partner_physics.',
          tip='The part of the pump linewidth due to the coupling to its waveguide.\n\n0 takes it from a loss '
              'budget of the pump physics.'),
    Param('idler_linewidth', 'float', 0.0, label='Idler linewidth', unit='Hz', min=0.0,
          visible_if=(('process', (CHI2_NONDEGENERATE,)),),
          help='kappa / (2 pi) of the idler resonance for the threshold; 0 = 2 Im(omega) of the eigen solve.',
          tip='Total linewidth of the idler resonance.' + _LINEWIDTH_TIP_END),
)

_NONLINEAR_COUPLING_DESCRIPTION = (
    'Vacuum coupling rates between resonances of the eigen solves (eigenfrequency study: every physics; quantum_noise: '
    'this physics and partner_physics as optical physics), from the kept window fields: the cell-centre E of each '
    'resonance (hz: face fields of the curl averaged to the cells, at the complex resonance omega) on the loss '
    "budget's interior window rows, per photon E~ = sqrt(hbar omega / (4 U' L)) conj(E) with U' the stored energy "
    'per length, summed over the selected cells (both physics: their common window rows). chi2 (d model frame, '
    'Kleinman part): hbar g = -2 eps0 c_p c_s^2 L sum d_ijk conj(E_p,i) E_s,j E_s,k dA (degenerate; '
    'non-degenerate -4 eps0 c_p c_s c_i L ...) for H = hbar g (a_p a_s^dag^2 + h.c.) (no 1/2: the DPO gain is eps = '
    '2 |g| |alpha_p|, pump parameter sigma = eps / (kappa_s / 2) = sqrt(P / P_th)). Kerr: K = -(4 eps0^2 c / hbar) '
    'c_m^4 L sum n0^2 n2 (2 |E|^4 + |E.E|^2) / 3 dA for H = (hbar K / 2) a^dag^2 a^2 (omega(n) = omega + K n; uniform '
    'field: -hbar omega^2 c n2 / (n0^2 V_Kerr)), cross-Kerr K_12 (= 2 K for one field), four-wave mixing g (= K for '
    "equal overlaps). Result 'table', one row, the columns of the process only: mode, partner_mode, idler_mode, "
    'frequency, partner_frequency [Hz], frequency_mismatch (chi2: f_p - f_s - f_i, FWM: 2 f_p - f_s - f_i) [Hz], '
    'coupling_rate |g| / (2 pi) [Hz], coupling_phase arg g [deg] (sets the squeezing angle only), self_kerr, '
    'partner_self_kerr, cross_kerr (K / (2 pi) [Hz per photon], negative for n2 > 0), threshold_power P_th = hbar '
    'omega_p kappa_p^2 kappa_s^2 / (64 |g|^2 kappa_pe) [W] (non-degenerate: kappa_s kappa_i / 16; pump on resonance '
    'through its port) and shg_efficiency P_2w / P_w^2 = 64 |g|^2 omega_p kappa_se^2 kappa_pe / (hbar omega_s^2 '
    'kappa_s^4 kappa_p^2) [1/W] (doubly resonant, matched; eta_SHG P_th = (omega_p kappa_se / (omega_s kappa_s))^2), '
    'each only when its decay rates are known (linewidth params, else 2 Im omega and the loss_budget port rate; a '
    "note says what is missing). Extras: rates (the same numbers in rad/s, W, 1/W, with mode numbers, physics names "
    "and kappa sources: what the parametric source reads), notes, process, length, cells. The eigen solves of both "
    'physics skip the E2 polish while fields are kept (converged vectors). Tensor grids; refused: polar grids, Bloch '
    'phases, mirror faces, conformal PEC, Kerr on anisotropic cells (eps_xx != eps_yy, eps_xy, gyration: with '
    "model_check 'warning' the isotropic tensor of their mean permittivity).")
_NONLINEAR_COUPLING_SUMMARY = (
    'Computes how strongly the selected nonlinear material couples resonances, per photon: the second-order coupling '
    'between a resonance and one at twice its frequency (with the pump power at which a parametric oscillator starts '
    'and the frequency-doubling efficiency), or the Kerr frequency shift per photon and the coupling between Kerr '
    'resonances.')


def _apply_nonlinear_coupling(ctx, solver, feature_spec, values, selection):
    """Attach the record and the solver-side NonlinearModeCoupling (its own resonances requested); the partner's
    resonance is requested by the partner's create (request_partner_mode_fields)."""
    physics_spec = _owning_physics(ctx.spec, feature_spec)
    if not hasattr(solver, 'add_nonlinear_coupling'):
        raise TypeError(f"nonlinear_mode_coupling '{feature_spec.name}': the solver {type(solver).__name__} of "
                        f"'{physics_spec.name}' keeps no mode fields (tensor-grid em_fdfd_ez / _hz only)")
    cells = np.asarray(to_host(ctx.domain_mask(selection.entities)), dtype=bool)
    record = _record(solver, physics_spec, feature_spec, NONLINEAR_COUPLING_FEATURE, values)
    return solver.add_nonlinear_coupling(NonlinearModeCoupling(record, cells, voigt_tensor(values)))


def _nonlinear_coupling_result(session, solver, coupling, feature_spec, options):
    return record_result(coupling.record, 'the nonlinear mode coupling is evaluated after the eigen solves of an '
                                          f'{EIGENFREQUENCY_STUDY} or {QUANTUM_NOISE_STUDY} study')


def request_partner_mode_fields(ctx, physics_spec, solver):
    """em_fdfd_ez / _hz create: request the partner_mode fields of every enabled chi2 nonlinear_mode_coupling of
    another physics naming physics_spec as partner_physics (built before or after its owner, so the request cannot
    wait for the owner's apply); TypeError for a solver without request_mode_fields (a triangles mesh)."""
    for owner in ctx.spec.physics:
        if owner.name == physics_spec.name:
            continue
        for feature in owner.features:
            if not (feature.enabled and feature.type == NONLINEAR_COUPLING_FEATURE and isinstance(feature.params, dict)
                    and feature.params.get(PARTNER_PHYSICS_PARAM) == physics_spec.name):
                continue
            values = resolve_values(_NONLINEAR_COUPLING_PARAMS, feature.params, ctx.parameters)
            if values['process'] not in CHI2_PROCESSES:   # kerr refuses a partner at its apply
                continue
            label = f"nonlinear_mode_coupling '{owner.name}.{feature.name}'"
            if not hasattr(solver, 'request_mode_fields'):
                raise TypeError(f"{label}: partner_physics '{physics_spec.name}' ({type(solver).__name__}) keeps no "
                                'mode fields (tensor-grid em_fdfd_ez / _hz only)')
            solver.request_mode_fields([values[PARTNER_MODE_PARAM]], label)


def stores_mode_fields(spec, physics_name) -> bool:
    """True when an enabled nonlinear_mode_coupling owned by physics_name or naming it as partner_physics makes its
    eigen solves keep mode fields (estimates)."""
    for physics in spec.physics:
        for feature in physics.features:
            if not (feature.enabled and feature.type == NONLINEAR_COUPLING_FEATURE):
                continue
            partner = feature.params.get(PARTNER_PHYSICS_PARAM) if isinstance(feature.params, dict) else None
            if physics_name in (physics.name, partner):
                return True
    return False


def skips_rayleigh_polish(spec, physics_name) -> bool:
    """True when the em_fdfd_ez / _hz eigen solve of physics_name skips the E2 Rayleigh polish (fdfd_2d: a loss
    budget requested by an enabled BUDGET_REQUEST_FEATURES feature, or kept mode fields, stores_mode_fields): ARPACK
    then runs to the eigen tolerance on a complex128 basis (the estimates' polished_double test)."""
    physics = next((item for item in spec.physics if item.name == physics_name), None)
    if physics is not None and any(feature.enabled and feature.type in BUDGET_REQUEST_FEATURES
                                   for feature in physics.features):
        return True
    return stores_mode_fields(spec, physics_name)


def _resonance_count(vctx):
    """Resonances the study solves per FDFD physics (eigenfrequency n_resonances, quantum_noise n_optical_resonances),
    None in other studies or when the study settings do not resolve."""
    key = {EIGENFREQUENCY_STUDY: 'n_resonances', QUANTUM_NOISE_STUDY: 'n_optical_resonances'}.get(vctx.study_type)
    if key is None:
        return None
    study_values = vctx.values(vctx.registry.study_type(vctx.study_type).params, vctx.spec.study.settings)
    return None if study_values is None or study_values.get(key) is None else int(study_values[key])


def _setting_number(vctx, physics_spec, name):
    """float of a physics setting given as a number or a parameter name, None otherwise."""
    raw = physics_spec.settings.get(name)
    if isinstance(raw, str):
        raw = vctx.parameters.get(raw)
    return float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else None


def _grid_issues(vctx, physics_spec, path):
    """Errors for what the coupling sums refuse at run time, where the spec shows it: polar grid, mirror faces, a
    numeric Bloch phase (an expression is checked by the solver)."""
    issues = []
    if vctx.spec.domain.coordinates != 'cartesian':
        issues.append(Issue('error', path, f'{vctx.spec.domain.coordinates} coordinates: the nonlinear coupling sums '
                                           'need a Cartesian grid'))
    mirrors = [face for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')
               if physics_spec.settings.get(f'bc_{face}') in ('symmetric', 'antisymmetric')]
    if mirrors:
        issues.append(Issue('error', path, f"'{physics_spec.name}' has mirror faces {', '.join(mirrors)}: the "
                                           'coupling sums need the whole cavity (unfold the mirror)'))
    for name in ('bloch_kx', 'bloch_ky'):
        value = _setting_number(vctx, physics_spec, name)
        if value:
            issues.append(Issue('error', path, f"'{physics_spec.name}' has {name} = {value:g} rad/m: the coupling "
                                               'sums do not handle Bloch phases (set it to 0)'))
    return issues


def _partner_mesh_issues(vctx, physics_spec, partner, path) -> list:
    """chi2 partner: error on an element mesh (its solver keeps no mode fields: request_partner_mode_fields raises
    at the build) and on another mesh than this physics' (the sums multiply both fields cell by cell); unknown mesh
    names are reported elsewhere."""
    own_mesh, partner_mesh = vctx.spec.find_mesh(physics_spec), vctx.spec.find_mesh(partner)
    if partner_mesh is None:
        return []
    if partner_mesh.kind in FREE_MESH_KINDS:
        return [Issue('error', path, f"partner_physics '{partner.name}' runs on the {partner_mesh.kind} mesh "
                                     f"'{partner_mesh.name}': only tensor-grid em_fdfd_ez / _hz solves keep the mode "
                                     'fields the coupling sums read (put the partner on a tensor mesh)')]
    if own_mesh is not None and own_mesh.name != partner_mesh.name:
        return [Issue('error', path, f"partner_physics '{partner.name}' runs on mesh '{partner_mesh.name}', "
                                     f"'{physics_spec.name}' on '{own_mesh.name}': the coupling sums multiply both "
                                     'mode fields cell by cell, so both physics need the same mesh')]
    return []


def _validate_nonlinear_coupling(vctx, physics_spec, feature_spec, values):
    """Process / mode / partner rules, d and n2 present, Kleinman symmetry (warning), the partner wavelength near
    half of this one (warning), linewidth order, mode numbers within the study's count, grid refusals, study issues."""
    path = feature_path(physics_spec, feature_spec)
    issues = []

    def error(message):
        issues.append(Issue('error', path, message))

    process = values['process']
    mode, partner_mode, idler = values[OPTICAL_MODE_PARAM], values[PARTNER_MODE_PARAM], values[IDLER_MODE_PARAM]
    partner_name = values.get(PARTNER_PHYSICS_PARAM) or None
    partner = next((physics for physics in vctx.spec.physics if physics.name == partner_name), None)
    issues += _grid_issues(vctx, physics_spec, path)
    numbers = [mode]
    if process in CHI2_PROCESSES:
        if partner_name is None:
            error(f'{process} needs partner_physics: the em_fdfd_ez / em_fdfd_hz physics holding the pump resonance')
        elif partner_name == physics_spec.name:
            error('partner_physics must be another physics (its eigen solve targets the pump near half this '
                  'wavelength)')
        elif partner is None or partner.type not in _FDFD_TYPES:
            error(f"partner_physics '{partner_name}' is not an {' / '.join(_FDFD_TYPES)} physics of the model")
        else:
            issues += _grid_issues(vctx, partner, path)
            issues += _partner_mesh_issues(vctx, physics_spec, partner, path)
            own_wavelength = _setting_number(vctx, physics_spec, 'wavelength')
            pump_wavelength = _setting_number(vctx, partner, 'wavelength')
            if own_wavelength and pump_wavelength and \
                    abs(pump_wavelength / (0.5 * own_wavelength) - 1.0) > _PARTNER_WAVELENGTH_WARNING:
                issues.append(Issue('warning', path, f"partner '{partner_name}' targets {pump_wavelength:.6g} m, "
                                                     f'not near half of {own_wavelength:.6g} m: its resonance '
                                                     'nearest the target may not be the pump (check '
                                                     'frequency_mismatch)'))
            if not eigen_solved(vctx.spec, partner_name):
                issues.append(Issue('warning', path, f"this study does not eigen-solve partner '{partner_name}': the "
                                                     'coupling will be missing'))
        if partner_mode < 1:
            error('partner_mode (the pump resonance) must be >= 1 for chi2')
        if process == CHI2_NONDEGENERATE:
            if idler < 1 or idler == mode:
                error(f'chi2_nondegenerate needs an idler_mode >= 1 other than optical_mode {mode}, got {idler}')
            numbers.append(idler)
        d_tensor = voigt_tensor(values)
        if not np.any(d_tensor):
            error('every d_il is 0: set the chi2 coefficients of the selected material')
        elif kleinman_asymmetry(d_tensor) > KLEINMAN_TOLERANCE:
            issues.append(Issue('warning', path, 'd is not Kleinman-symmetric (d_ijk changes under index '
                                                 'permutation): the Hamiltonian rates use its symmetric part'))
        for prefix in ('', 'partner_'):
            total, external = values[f'{prefix}linewidth'], values[f'{prefix}external_linewidth']
            if total > 0.0 and external > total:
                error(f'{prefix}external_linewidth {external:g} Hz exceeds {prefix}linewidth {total:g} Hz')
    else:
        if partner_name is not None:
            error('kerr reads resonances of this physics only: clear partner_physics')
        if values['n2'] == 0.0:
            error('kerr needs a non-zero n2 of the selected material')
        if partner_mode == mode:
            error(f'partner_mode {partner_mode} is optical_mode itself: set 0 (self-Kerr only) or another resonance')
        if idler and not partner_mode:
            error('four-wave mixing (idler_mode > 0) needs partner_mode as its signal')
        if idler and idler in (mode, partner_mode):
            error(f'idler_mode {idler} repeats optical_mode / partner_mode')
        numbers += [number for number in (partner_mode, idler) if number]
    count = _resonance_count(vctx)
    if count is not None:
        too_large = sorted({number for number in numbers if number > count})
        if process in CHI2_PROCESSES and partner_mode > count:
            too_large.append(partner_mode)
        if too_large:
            error(f"resonance number(s) {', '.join(map(str, too_large))} exceed the {count} resonances the study "
                  'solves per physics (n_resonances / n_optical_resonances)')
    if not eigen_solved(vctx.spec, physics_spec.name):
        issues.append(Issue('warning', path, f'nonlinear_mode_coupling is filled by an {EIGENFREQUENCY_STUDY} or '
                                             f'{QUANTUM_NOISE_STUDY} study (this model runs {vctx.study_type}): its '
                                             'result will be missing'))
    if eigen_factorization(vctx.solvers(physics_spec)) in MIXED_FACTORIZATIONS:
        issues.append(Issue('info', path, 'a mixed eigen factorization stops the eigenvectors at ~1e-6: the coupling '
                                          'rates carry that relative error'))
    return issues


def _nonlinear_coupling_memory(values, n_selected_cells, mesh):
    """Host: the kept mode fields (MODE_FIELD_BYTES per cell and mode, the partner's counted here), the window rows
    of each solve, the selection mask and the sum temporaries; run backend transient: the hz face fields of one
    resonance (phase MODE_FIELD_PHASE)."""
    cells = int(mesh.n_cells)
    chi2 = values.get('process', CHI2_DEGENERATE) in CHI2_PROCESSES
    modes = 1 + bool(values.get(IDLER_MODE_PARAM)) + (1 if chi2 else bool(values.get(PARTNER_MODE_PARAM)))
    window_bytes = (2 * BOOL_BYTES + 2 * FLOAT64_BYTES + INT64_BYTES) * cells   # rows, isotropy, areas, n0^2, index
    return MemoryEstimate.from_items(
        host_items=(('nonlinear coupling mode fields', MODE_FIELD_BYTES * cells * modes),
                    ('nonlinear coupling windows', window_bytes * (2 if chi2 else 1)),
                    ('nonlinear coupling selection', BOOL_BYTES * cells),
                    ('nonlinear coupling sums', 4 * MODE_FIELD_BYTES * cells)),
        transient_items=((MODE_FIELD_PHASE, 'nonlinear coupling face fields', 4 * COMPLEX128_BYTES * cells),),
        build_extra=BOOL_BYTES * cells)


def nonlinear_coupling_feature():
    """FeatureType 'nonlinear_mode_coupling' of em_fdfd_ez / em_fdfd_hz (tensor grids)."""
    return FeatureType(NONLINEAR_COUPLING_FEATURE, 'Nonlinear mode coupling', 'monitor', 'domain',
                       params=_NONLINEAR_COUPLING_PARAMS, result_kind='table',
                       description=_NONLINEAR_COUPLING_DESCRIPTION, summary=_NONLINEAR_COUPLING_SUMMARY,
                       apply=_apply_nonlinear_coupling, result=_nonlinear_coupling_result,
                       validate=_validate_nonlinear_coupling, memory_estimate=_nonlinear_coupling_memory)


# ---- squeezing_transfer: em_fdfd_ez / em_fdfd_hz (tensor grids), driven solves ----
SQUEEZING_TRANSFER_FEATURE = 'squeezing_transfer'
MODE_SOURCE_FEATURE = 'mode_source'
_TRANSFER_DIRECTIONS = ('positive', 'negative')
TRANSMISSION_ROUNDING = 1e-6   # transmission up to 1 + this: power-balance round-off, used as 1 (note); above: error
_SQUEEZING_TRANSFER_PARAMS = (
    Param('source', 'str', '', label='Squeezed input',
          help="Name of the enabled mode_source of this physics that carries the squeezed light ('' = the only "
               'enabled one); it must be the only enabled source of the physics (other light would reach the '
               'detector unaccounted).',
          tip='The mode source that launches the squeezed light; empty uses the only one.'),
    Param('monitor', 'str', '', label='Detector port',
          help="Name of the enabled mode_monitor of this physics whose mode is detected ('' = the only enabled one).",
          tip='The mode monitor whose waveguide mode goes to the detector; empty uses the only one.'),
    Param('direction', 'choice', 'positive', label='Direction', choices=_TRANSFER_DIRECTIONS,
          choice_labels=(('positive', 'Toward +x / +y'), ('negative', 'Toward -x / -y')),
          help='Direction of the detected light at the monitor line (its normal axis).',
          tip='Which way the detected light travels through the monitor line.'),
    Param('squeezing_db', 'float', 10.0, label='Input squeezing', unit='dB', min=0.0,
          help='Squeezing of the input light, in dB below shot noise (positive): V_sq = 10^(-dB / 10).',
          tip='How far the noise of the squeezed quadrature lies below shot noise at the input, in decibels.'),
    Param('antisqueezing_db', 'float', 0.0, label='Input antisqueezing', unit='dB', min=0.0,
          help='Antisqueezing of the input, dB above shot noise; 0 = a pure state (= squeezing_db). Not below '
               'squeezing_db (uncertainty).',
          tip='How far the noise of the other quadrature lies above shot noise at the input.\n\n0 assumes an ideal '
              '(pure) squeezed state.'),
    Param('detector_efficiency', 'float', 1.0, label='Detector efficiency', unit='1', min=0.0, min_exclusive=True,
          max=1.0,
          help='Efficiency of the detection after the monitored mode (photodiode quantum efficiency, mode matching).',
          tip='Share of the arriving light the detector registers (1 = perfect).'),
)
_SQUEEZING_TRANSFER_DESCRIPTION = (
    'Squeezed light carried through the structure of a driven solve, single mode and broadband (no cavity '
    "dynamics: each wavelength's linear transfer is a beam splitter). Per solved wavelength the transmission T = "
    '|a / (sqrt(P) e^{j phase})|^2 of the source mode into the monitored mode in the chosen direction (the mode '
    "monitor's fraction rule; T in (0, 1], values up to 1 + "
    f'{TRANSMISSION_ROUNDING:g} are power-balance round-off and used as 1 with a note, larger ones stop the run), '
    'efficiency eta = T x detector_efficiency, and each quadrature variance V -> eta V + (1 - eta) (shot-noise '
    "units, vacuum entering every loss: model.quantum_seam.squeezing_transfer). Result 'xy' vs ascending wavelength "
    '[m]: series transmission, efficiency [1], squeezing_db and antisqueezing_db [dB] of the output (negative = '
    'below shot noise, the sign of output_noise_db); extras frequency [Hz], wavelength [m], notes. Needs exactly one '
    'enabled source in the physics, the named mode_source. Tensor grids.')


class SqueezingTransfer:
    """The squeezing_transfer feature object: physics, the resolved source / monitor feature names and the values."""

    def __init__(self, physics, source, monitor, values):
        self.physics, self.source, self.monitor, self.values = physics, source, monitor, dict(values)


def _only_feature(physics_spec, feature_type, name, feature_name):
    """The named enabled feature of `feature_type` of physics_spec ('' = the only enabled one) -> (name, problem)."""
    names = [feature.name for feature in physics_spec.features if feature.enabled and feature.type == feature_type]
    if name:
        if name not in names:
            return None, (f"{feature_name} '{name}' is not an enabled {feature_type} of '{physics_spec.name}' "
                          f"(enabled: {', '.join(names) or 'none'})")
        return name, None
    if len(names) != 1:
        return None, (f"{feature_name} is empty and '{physics_spec.name}' has {len(names)} enabled {feature_type} "
                      f"features ({', '.join(names) or 'none'}): name one")
    return names[0], None


def _apply_squeezing_transfer(ctx, solver, feature_spec, values, selection):
    physics_spec = _owning_physics(ctx.spec, feature_spec)
    names = []
    for feature_type, param in ((MODE_SOURCE_FEATURE, 'source'), (MODE_MONITOR_FEATURE, 'monitor')):
        name, problem = _only_feature(physics_spec, feature_type, values[param], param)
        if problem is not None:
            raise ValueError(f"squeezing_transfer '{feature_spec.name}': {problem}")
        names.append(name)
    return SqueezingTransfer(physics_spec.name, *names, values)


def _squeezing_transfer_result(session, solver, transfer, feature_spec, options):
    """The seam's squeezing_transfer of the monitored transmission per recorded wavelength (description)."""
    from ...model.quantum_seam import squeezing_transfer   # physics reaches the seam inside functions only
    label = f"squeezing_transfer '{transfer.physics}.{feature_spec.name}'"
    source = session.features.get((transfer.physics, transfer.source))
    monitor = session.features.get((transfer.physics, transfer.monitor))
    if not isinstance(source, ModeSourcePhasor) or not isinstance(monitor, HarmonicModeMonitor):
        raise ValueError(f"{label}: '{transfer.source}' / '{transfer.monitor}' are not a built FDFD mode source / "
                         'mode monitor of the physics')
    if len(solver.sources) != 1 or solver.sources[0] is not source:
        raise ValueError(f"{label}: the physics has {len(solver.sources)} sources; the transmission needs the mode "
                         f"source '{transfer.source}' alone")
    omegas, a_positive, a_negative, _ = monitor.recorded()
    amplitude = a_positive if transfer.values['direction'] == 'positive' else a_negative
    transmission = np.abs(amplitude / source.incident_amplitude) ** 2
    largest = float(np.max(transmission))
    if not np.all(np.isfinite(transmission)) or largest > 1.0 + TRANSMISSION_ROUNDING:
        raise ValueError(f'{label}: transmission up to {largest:.9g} exceeds 1 (monitor upstream of the source, '
                         'another light path, or a gain material): no passive loss channel')
    notes = []
    used = transmission
    if largest > 1.0:
        used = np.minimum(transmission, 1.0)
        notes.append(f'transmission up to {largest:.9g} (power-balance round-off within {TRANSMISSION_ROUNDING:g}) '
                     'used as 1')
    values = transfer.values
    output = squeezing_transfer(used, values['squeezing_db'], values['antisqueezing_db'],
                                values['detector_efficiency'])
    frequency = omegas / (2.0 * math.pi)
    wavelength = C0 / frequency
    series = {'transmission': transmission, 'efficiency': np.asarray(output['efficiency'], dtype=np.float64),
              'squeezing_db': np.asarray(output['squeezing_db'], dtype=np.float64),
              'antisqueezing_db': np.asarray(output['antisqueezing_db'], dtype=np.float64)}
    units = {'transmission': '1', 'efficiency': '1', 'squeezing_db': 'dB', 'antisqueezing_db': 'dB'}
    return {'kind': 'xy', 'x': wavelength, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'Output noise',
            'series': series, 'series_units': units, 'frequency': frequency, 'wavelength': wavelength.copy(),
            'notes': notes}


def _validate_squeezing_transfer(vctx, physics_spec, feature_spec, values):
    """Errors for a source / monitor that is not one enabled mode_source / mode_monitor of this physics, other enabled
    sources, antisqueezing below squeezing; warning outside driven studies."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    source = None
    for feature_type, param in ((MODE_SOURCE_FEATURE, 'source'), (MODE_MONITOR_FEATURE, 'monitor')):
        name, problem = _only_feature(physics_spec, feature_type, values[param], param)
        if problem is not None:
            issues.append(Issue('error', path, problem))
        elif feature_type == MODE_SOURCE_FEATURE:
            source = name
    categories = {feature_type.name: feature_type.category
                  for feature_type in vctx.registry.physics_type(physics_spec.type).features}
    others = [feature.name for feature in physics_spec.features
              if feature.enabled and feature.name != source and categories.get(feature.type) == 'source']
    if others:
        issues.append(Issue('error', path, f"other enabled sources {', '.join(others)}: their light would reach the "
                                           'detector as part of the squeezed beam; disable them'))
    squeezing, antisqueezing = values['squeezing_db'], values['antisqueezing_db']
    if 0.0 < antisqueezing < squeezing:
        issues.append(Issue('error', path, f'antisqueezing_db {antisqueezing:g} below squeezing_db {squeezing:g}: '
                                           'the input state would violate the uncertainty relation'))
    if vctx.study_type not in (FREQUENCY_DOMAIN_STUDY, STATIONARY_STUDY):
        issues.append(Issue('warning', path, f'squeezing_transfer reads driven solves ({FREQUENCY_DOMAIN_STUDY} or '
                                             f'{STATIONARY_STUDY}; this model runs {vctx.study_type}): its result '
                                             'may be missing'))
    return issues


def squeezing_transfer_feature():
    """FeatureType 'squeezing_transfer' of em_fdfd_ez / em_fdfd_hz (tensor grids)."""
    return FeatureType(SQUEEZING_TRANSFER_FEATURE, 'Squeezing transfer', 'monitor', None,
                       params=_SQUEEZING_TRANSFER_PARAMS, result_kind='xy',
                       description=_SQUEEZING_TRANSFER_DESCRIPTION,
                       summary='Follows squeezed light through the structure: how much of the input squeezing is '
                               'left at the detector for each wavelength, from the transmission into the detected '
                               'waveguide mode.',
                       apply=_apply_squeezing_transfer, result=_squeezing_transfer_result,
                       validate=_validate_squeezing_transfer)


# ---- parametric_source: em_fdfd_ez / em_fdfd_hz (tensor grids), quantum_noise study ----
# Requests the loss budget with its port at apply (as cavity_drive); the quantum_noise parametric stage fills the
# record (model.study_quantum_noise), a quantum_readout it names is filled from the same numbers.
_PAIR_VISIBLE = (('process', PARAMETRIC_PAIR_PROCESSES),)
_CHI2_SOURCE_VISIBLE = (('process', (PARAMETRIC_DEGENERATE, PARAMETRIC_NONDEGENERATE)),)
_PUMP_POWER_VISIBLE = (('pump', (PUMP_POWER_INPUT,)),)
_PARAMETRIC_SOURCE_PARAMS = (
    Param('process', 'choice', PARAMETRIC_DEGENERATE, label='Process', choices=PARAMETRIC_PROCESSES,
          choice_labels=((PARAMETRIC_DEGENERATE, 'Second order, one squeezed resonance'),
                         (PARAMETRIC_NONDEGENERATE, 'Second order, signal and idler pair'),
                         (PARAMETRIC_KERR, 'Kerr, pumped resonance'),
                         (PARAMETRIC_KERR_PAIR, 'Kerr four-wave-mixing pair (not supported)')),
          help='degenerate: a chi2 degenerate parametric oscillator below threshold (pump at about twice the '
               'frequency of optical_mode; quadrature squeezing). nondegenerate: chi2 signal (optical_mode) and idler '
               '(idler_mode) of one pump (two-mode squeezing: X_s - X_i and P_s + P_i squeezed). kerr: the Kerr '
               'mode optical_mode driven by its own pump laser (pump_power, pump_detuning), linearised about its '
               'intracavity field (needs a kerr nonlinear_mode_coupling). kerr_pair is refused: the coupling table '
               'has no pump-idler cross-Kerr and the pair model assumes equal overlaps of every Kerr term.',
          tip='Which nonlinear process makes the squeezed light.\n\n- Second order, one resonance: a pump at twice the '
              'frequency makes one resonance quieter than vacuum in one quadrature.\n- Second order, pair: the pump '
              'splits into two resonances whose joint noise is quieter than vacuum (entangled light).\n- Kerr: a '
              'laser drives one resonance; the intensity-dependent index squeezes its own light.\n- Kerr pair: not '
              'available yet.'),
    Param('pump', 'choice', PUMP_PARAMETER_INPUT, label='Pump given as', choices=PUMP_INPUTS,
          choice_labels=((PUMP_PARAMETER_INPUT, 'Fraction of threshold'), (PUMP_POWER_INPUT, 'Pump power')),
          help='pump_parameter: sigma given directly (chi2 only, no coupling needed). pump_power: the pump power '
               'and detuning with the nonlinear_mode_coupling named in coupling (its |g| and pump decay rates; '
               'kerr: its self-Kerr shift); sigma = sqrt(P / P_th) follows.',
          tip='Give the pump as a fraction of the oscillation threshold, or as a power in watts together with the '
              'computed nonlinear coupling.'),
    Param(PUMP_PARAMETER_INPUT, 'float', 0.5, label='Pump parameter', unit='1', min=0.0, min_exclusive=True,
          visible_if=(('pump', (PUMP_PARAMETER_INPUT,)),),
          help='sigma = sqrt(P / P_th): the pump amplitude over its value at the oscillation threshold for zero '
               'signal detuning (degenerate: eps / (kappa / 2), eps the parametric gain rate; non-degenerate: 2 g '
               '|alpha_p| / sqrt(kappa_s kappa_i)). Must lie below the threshold sqrt(1 + (2 Delta_s / kappa)^2) '
               '(1 at zero detuning). At zero detuning the best squeezing at zero frequency is 1 - 4 eta sigma / (1 '
               '+ sigma)^2 shot-noise units, eta = escape x detection efficiency.',
          tip='How hard the source is pumped, compared with the pump at which it would start to oscillate like a '
              'laser (1). 0.5 is half that pump amplitude, a quarter of its power. Must stay below 1.'),
    Param(COUPLING_PARAM, 'str', '', label='Nonlinear coupling', visible_if=_PUMP_POWER_VISIBLE,
          help='Name of the enabled nonlinear_mode_coupling of this physics that pump_power reads (process '
               'chi2_degenerate / chi2_nondegenerate / kerr matching process, with the same optical_mode and '
               'idler_mode); empty = the only one of that process. chi2 needs its pump decay rates '
               '(partner_linewidth, partner_external_linewidth or a loss_budget port of the pump physics).',
          tip='The nonlinear coupling feature that gives the strength of the process. Leave empty when there is '
              'only one.'),
    Param(PUMP_POWER_INPUT, 'float', 1e-3, label='Pump power', unit='W', min=0.0, min_exclusive=True,
          visible_if=_PUMP_POWER_VISIBLE,
          help='Pump power [W] arriving at the pump port (chi2: the port of the coupling\'s pump resonance, rate '
               'partner_external_linewidth; kerr: the port of this source). chi2 must stay below the oscillation '
               'threshold (run error naming both).',
          tip='Power of the pump laser arriving at the resonator, in watts.'),
    Param('pump_detuning', 'float', 0.0, label='Pump detuning', unit='Hz', visible_if=_PUMP_POWER_VISIBLE,
          help='chi2: pump laser minus the pump resonance [Hz] (lowers the intracavity pump: P_th grows by 1 + (2 '
               'Delta_p / kappa_p)^2). kerr: laser minus the Kerr-shifted resonance [Hz] (unique steady state; the '
               'unstable middle branch of a bistable drive fails the run).',
          tip='How far the pump laser is tuned from its resonance, in hertz (Kerr: from the resonance as shifted by '
              'the light).'),
    Param(OPTICAL_MODE_PARAM, 'int', 1, label='Squeezed resonance', min=1,
          help='Resonance number (1-based, as the optical solve) of the squeezed mode: the chi2 signal, the pumped '
               'Kerr mode.',
          tip='Which resonance of this physics carries the squeezed light (1 = the first one found).'),
    Param(IDLER_MODE_PARAM, 'int', 2, label='Idler resonance', min=1, visible_if=_PAIR_VISIBLE,
          help='Pairs: the idler resonance of this physics (not optical_mode); it leaves through the same port.',
          tip='The second resonance of the pair, which takes the other half of each split pump photon.'),
    Param(DRIVE_PORT_PARAM, 'str', '', label='Port',
          help='Name of the enabled mode_monitor through which the squeezed light leaves (kerr: the pump enters) '
               f"(its solved rate is kappa_ex); empty = an external port '{DRIVE_EXTERNAL_PORT}' of rate "
               'external_linewidth (> 0 required) added to the solved linewidth.',
          tip='The waveguide port (mode monitor) through which the squeezed light leaves the resonator. Leave empty '
              'and give the coupling linewidth for a coupler that is not part of the simulation.'),
    Param('linewidth', 'float', 0.0, label='Linewidth override', unit='Hz', min=0.0,
          help='kappa / (2 pi) [Hz] of optical_mode; 0 = the solved total with the port taken at external_linewidth. '
               'The source is authoritative for its signal rates (the coupling\'s own linewidth only sets its table '
               'threshold; a different one is noted).',
          tip='Width of the squeezed resonance in hertz.' + _LINEWIDTH_TIP_END),
    Param('external_linewidth', 'float', 0.0, label='Coupling linewidth override', unit='Hz', min=0.0,
          help='kappa_ex / (2 pi) [Hz] of optical_mode into the port; 0 = the solved port rate (required > 0 with '
               'port empty). <= linewidth. Escape efficiency = kappa_ex / kappa.',
          tip='How strongly the squeezed resonance is coupled to the output waveguide, as a linewidth in hertz. 0 '
              'uses the computed value of the port.'),
    Param('idler_linewidth', 'float', 0.0, label='Idler linewidth override', unit='Hz', min=0.0,
          visible_if=_PAIR_VISIBLE,
          help='kappa / (2 pi) [Hz] of idler_mode; 0 = from the solve (as linewidth).',
          tip='Width of the idler resonance in hertz.' + _LINEWIDTH_TIP_END),
    Param('idler_external_linewidth', 'float', 0.0, label='Idler coupling linewidth override', unit='Hz', min=0.0,
          visible_if=_PAIR_VISIBLE,
          help='kappa_ex / (2 pi) [Hz] of idler_mode into the port; 0 = the solved port rate (required > 0 with port '
               'empty).',
          tip='How strongly the idler resonance is coupled to the output waveguide, in hertz. 0 uses the computed '
              'value.'),
    Param('signal_detuning', 'float', 0.0, label='Signal detuning', unit='Hz', visible_if=_CHI2_SOURCE_VISIBLE,
          help='chi2: Delta_s / (2 pi) [Hz] = half the pump laser frequency minus the signal resonance (non-'
               'degenerate: the same for the idler, frame omega_s + omega_i = the pump laser). 0 = exact '
               'resonance, as P_th assumes; the solved frequency_mismatch of the coupling is reported, not applied '
               '(a real device is tuned to resonance). Raises the threshold to sqrt(1 + (2 Delta_s / kappa)^2).',
          tip='How far half the pump frequency lies from the squeezed resonance, in hertz. 0 means exactly on '
              'resonance, the usual operating point.'),
    Param(READOUT_PARAM, 'str', '', label='Measurement',
          help='Name of a quantum_readout of this physics that detects this light (its detection_efficiency, '
               'quadrature, quadrature_angle and port; its result is filled from this source and it needs no '
               'cavity_drive); empty = ideal detection (efficiency 1, the quietest quadrature) at port.',
          tip='Name of the measurement feature that detects this light. Leave empty for a perfect detector at the '
              'quietest quadrature.'),
)
_PARAMETRIC_SOURCE_DESCRIPTION = (
    'Squeezed light of one resonance (or a signal / idler pair) below threshold for the quantum_noise study (other '
    'studies leave the result empty): chi2 degenerate / non-degenerate parametric oscillation, or single-mode Kerr '
    'squeezing of a pumped resonance (kerr_pair refused). Decay rates as cavity_drive (the loss budget the feature '
    'requests with its port, overridden by linewidth / external_linewidth [Hz]); the pump as pump_parameter sigma '
    '(chi2) or pump_power [W] and pump_detuning [Hz] with a nonlinear_mode_coupling of this physics (chi2: |alpha_p|^2 '
    '= kappa_pe P / (hbar omega_L (kappa_p^2 / 4 + Delta_p^2)), gain eps = 2 |g| |alpha_p| (non-degenerate g '
    '|alpha_p|), sigma = eps / (kappa_s / 2) = sqrt(P / P_th), P_th the coupling table threshold for the same rates; '
    'kerr: n intracavity photons of the drive at detuning Delta from the Kerr-shifted resonance, linearised H = '
    '(-Delta + K n) a^dag a + (K n / 2)(a^dag^2 + a^2)). Detection: the quantum_readout named in readout '
    "(efficiency, fixed or optimal quadrature, port), else ideal. Result 'xy' vs analysis frequency [Hz]: "
    f"{', '.join(name for name, _unit in PARAMETRIC_SERIES[:5])} (output_noise, output_noise_db at the readout angle "
    'with a fixed-quadrature readout) [shot-noise units: 1 = vacuum, below 1 squeezed; dB = 10 log10, negative = below '
    'shot noise], optimal_angle [deg, (-90, 90]] of the squeezed quadrature; pairs add '
    f"{', '.join(name for name, _unit in PARAMETRIC_PAIR_SERIES)} ((X_s -+ X_i) / sqrt 2 of the two outputs at "
    'gain-frame angle 0; duan_sum = S(X_s - X_i) + S(P_s + P_i), below 2 = entangled). Angles: chi2 in the gain frame '
    '(0 = the amplified quadrature, 90 deg = the squeezed one at zero signal detuning; the coupling phase only rotates '
    'it), kerr from the amplitude quadrature of the light leaving the port. Extras: process, pump, pump_parameter, '
    'threshold_pump_parameter (sigma_th = sqrt(1 + (2 Delta_s / kappa)^2); None for kerr), threshold_power [W] (chi2 '
    'the oscillation threshold at these detunings, None without pump_power; kerr the bistability onset hbar omega '
    'kappa^3 / (3 sqrt 3 |K| kappa_ex)), pump_power [W], escape_efficiency, detection_efficiency, total_efficiency, '
    'best_squeezing_db and frequency_of_best [Hz], frequency, linewidth, external_linewidth, signal_detuning [Hz], '
    'port, readout, coupling, angle_reference, sources, idler (pairs), log_negativity (pairs, intracavity), '
    'photon_number and detuning_bare [Hz] (kerr), uncertainty_margin, commutator_residual, output_commutator_error '
    "(checked by the conservation checks 'quantum_uncertainty' / 'quantum_commutator'), notes. Run errors: at or "
    'above threshold (naming the power and the threshold), the unstable Kerr branch.')


def _apply_parametric_source(ctx, solver, feature_spec, values, selection):
    physics_spec = _owning_physics(ctx.spec, feature_spec)
    _request_drive_budget('fdfd', solver, physics_spec, feature_spec, values.get(DRIVE_PORT_PARAM) or '')
    return _record(solver, physics_spec, feature_spec, PARAMETRIC_SOURCE_FEATURE, values)


def _parametric_source_result(session, solver, record, feature_spec, options):
    return record_result(record, f'the parametric source is solved by the {QUANTUM_NOISE_STUDY} study')


def _source_couplings(vctx, physics_spec, process) -> list:
    """[(FeatureSpec, resolved values)] of the enabled nonlinear_mode_couplings of physics_spec whose process a
    parametric source of `process` reads (definition_quantum.PARAMETRIC_COUPLING_PROCESS; unresolvable ones left
    out: reported at the coupling)."""
    wanted, found = PARAMETRIC_COUPLING_PROCESS[process], []
    for feature in physics_spec.features:
        if feature.enabled and feature.type == NONLINEAR_COUPLING_FEATURE and isinstance(feature.params, dict):
            values = vctx.values(_NONLINEAR_COUPLING_PARAMS, feature.params)
            if values is not None and values['process'] == wanted:
                found.append((feature, values))
    return found


def _source_coupling_issues(vctx, physics_spec, values, error):
    """pump_power: one enabled coupling of the matching process (named, or the only one) on the same modes."""
    process, name = values['process'], values.get(COUPLING_PARAM) or ''
    wanted = PARAMETRIC_COUPLING_PROCESS[process]
    couplings = _source_couplings(vctx, physics_spec, process)
    chosen = [item for item in couplings if not name or item[0].name == name]
    if name and not chosen:
        error(f"coupling '{name}' is no enabled {wanted} {NONLINEAR_COUPLING_FEATURE} of '{physics_spec.name}' "
              f"(enabled {wanted}: {', '.join(feature.name for feature, _values in couplings) or 'none'})")
        return
    if len(chosen) != 1:
        error(f'pump_power needs one enabled {wanted} {NONLINEAR_COUPLING_FEATURE} of this physics (found '
              f"{len(chosen)}): {'name it in coupling' if chosen else 'add one'}")
        return
    feature, coupling = chosen[0]
    if coupling[OPTICAL_MODE_PARAM] != values[OPTICAL_MODE_PARAM]:
        error(f"coupling '{feature.name}' reads optical_mode {coupling[OPTICAL_MODE_PARAM]}, this source "
              f'{values[OPTICAL_MODE_PARAM]}: they must be the same resonance')
    if process == PARAMETRIC_NONDEGENERATE and coupling[IDLER_MODE_PARAM] != values[IDLER_MODE_PARAM]:
        error(f"coupling '{feature.name}' reads idler_mode {coupling[IDLER_MODE_PARAM]}, this source "
              f'{values[IDLER_MODE_PARAM]}: they must be the same resonance')


def _validate_parametric_source(vctx, physics_spec, feature_spec, values):
    """Study warning; process refusals (kerr_pair; kerr without pump_power); port and linewidth rules of the signal
    (and idler); mode numbers within the study's count; a pump_parameter at or above threshold at zero detuning; the
    coupling of pump_power; the named readout on this physics (the cross-feature rules: model.study_quantum_noise)."""
    path = feature_path(physics_spec, feature_spec)
    issues = _quantum_study_issues(vctx, path, PARAMETRIC_SOURCE_FEATURE)

    def error(message):
        issues.append(Issue('error', path, message))

    process, pump, port = values['process'], values['pump'], values.get(DRIVE_PORT_PARAM) or ''
    pair = process in PARAMETRIC_PAIR_PROCESSES
    issues += _port_issues('fdfd', physics_spec, path, port)
    if process == PARAMETRIC_KERR_PAIR:
        error('kerr_pair is not supported: the nonlinear_mode_coupling table has no pump-idler cross-Kerr, and the '
              'four-wave-mixing pair model takes every Kerr overlap equal, so its shifts would be wrong; use kerr '
              '(squeezing of the pumped resonance) or a chi2 process')
    if process == PARAMETRIC_KERR and pump != PUMP_POWER_INPUT:
        error('kerr has no oscillation threshold to scale a pump parameter by (its limit is the bistability): set '
              'pump to pump_power with a kerr nonlinear_mode_coupling of this resonance')
    mode, idler = values[OPTICAL_MODE_PARAM], values[IDLER_MODE_PARAM]
    if pair and idler == mode:
        error(f'idler_mode {idler} is optical_mode itself: the pair needs two resonances')
    count = _resonance_count(vctx)
    numbers = sorted({mode, idler} if pair else {mode})
    if count is not None and any(number > count for number in numbers):
        error(f"resonance number(s) {', '.join(str(number) for number in numbers if number > count)} exceed the "
              f'{count} resonances the study solves (n_optical_resonances)')
    for prefix in ('', 'idler_') if pair else ('',):
        total, external = values[f'{prefix}linewidth'], values[f'{prefix}external_linewidth']
        if not port and external <= 0.0:
            error(f"no solved port: set {prefix}external_linewidth > 0 (the external port '{DRIVE_EXTERNAL_PORT}') "
                  'or name a mode_monitor port')
        if total > 0.0 and external > total:
            error(f'{prefix}external_linewidth {external:g} Hz exceeds {prefix}linewidth {total:g} Hz')
    if (pump == PUMP_PARAMETER_INPUT and process != PARAMETRIC_KERR and values['signal_detuning'] == 0.0
            and values[PUMP_PARAMETER_INPUT] >= 1.0):
        error(f'pump_parameter {values[PUMP_PARAMETER_INPUT]:g} is at or above the oscillation threshold (1 at zero '
              'signal detuning): the below-threshold source model does not apply')
    if pump == PUMP_POWER_INPUT and process != PARAMETRIC_KERR_PAIR:
        _source_coupling_issues(vctx, physics_spec, values, error)
    readout = values.get(READOUT_PARAM) or ''
    readouts = [feature.name for feature in physics_spec.features
                if feature.enabled and feature.type == QUANTUM_READOUT_FEATURE]
    if readout and readout not in readouts:
        error(f"readout '{readout}' is no enabled {QUANTUM_READOUT_FEATURE} of '{physics_spec.name}' (enabled: "
              f"{', '.join(readouts) or 'none'})")
    return issues


def parametric_source_feature():
    """FeatureType 'parametric_source' of em_fdfd_ez / em_fdfd_hz (tensor grids)."""
    return FeatureType(PARAMETRIC_SOURCE_FEATURE, 'Parametric source', 'monitor', None,
                       params=_PARAMETRIC_SOURCE_PARAMS, result_kind='xy', description=_PARAMETRIC_SOURCE_DESCRIPTION,
                       summary='Squeezed light from a nonlinear resonator pumped below the point where it would start '
                               'to oscillate: how far its noise drops below that of vacuum (and how far the other '
                               'quadrature rises) at each frequency, with the losses on the way to the detector. For '
                               'the quantum noise study.',
                       apply=_apply_parametric_source, result=_parametric_source_result,
                       validate=_validate_parametric_source, memory_estimate=_drive_memory('fdfd'))
