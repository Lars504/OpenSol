"""Quantum-facing features of the EM types, one block per feature: 'loss_budget' (decay-rate budget of each optical
resonance: absorption, ports, radiation; em_fdfd_ez / _hz on tensor grids, em_fdfd_bor, em_modes rings) and
'stored_photons' (stored energy and photons per watt of a driven em_fdfd_ez / _hz solution); the later packages add
cavity_drive, quantum_readout and parametric_source here."""
import math

import numpy as np

from ...core.backend import to_host
from ...core.memory_estimate import BOOL_BYTES, COMPLEX128_BYTES, FLOAT64_BYTES, INT64_BYTES, MemoryEstimate
from ...model.definition_helpers import eigen_factorization
from ...model.definition_quantum import (LOSS_BUDGET_COLUMNS, LOSS_BUDGET_FEATURE, LOSS_BUDGET_UNITS,
                                         STORED_PHOTONS_FEATURE, QuantumFeatureRecord, attach)
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_DOMAIN_STUDY, MODE_ANALYSIS_STUDY, OPTOMECHANICAL_STUDIES,
                             STATIONARY_STUDY, FeatureType, Issue, Param, feature_path)
from ...solvers.arpack_shift_invert import MIXED_FACTORIZATIONS
from .definition_common import eigen_solved
from .resonance_budget import (LOSS_BUDGET_PORT_PHASE, LOSS_BUDGET_TOLERANCE, NO_MATERIAL_REGION,
                               PORT_OVERCOUNT_TOLERANCE, PORT_REFLECTION_WARNING, TARGET_OFFSET_WARNING,
                               photons_per_watt)

MODE_MONITOR_FEATURE = 'mode_monitor'   # the em_fdfd_ez / _hz feature a loss_budget port names
_BUDGET_VECTORS = 12                    # complex128 temporaries per unknown inside pencil_budget (one resonance)
_PORT_FIELDS = 5                        # complex128 full-grid arrays per resonance in the port step (field, 2 x 2
                                        # face fields)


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
    target_offset (per row), notes, budget_tolerance, port_overcount_tolerance."""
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
        escape = external / kappa if kappa != 0.0 else 0.0
        row = [budget['resonance_number'], omega_real / (2.0 * math.pi), _rate_hz(kappa),
               _rate_hz(budget['kappa_absorption']), _rate_hz(budget['kappa_out']), _rate_hz(external),
               _rate_hz(budget['kappa_radiation']), _quality(omega_real, kappa),
               _quality(omega_real, budget['kappa_absorption']), _quality(omega_real, budget['kappa_radiation']),
               _quality(omega_real, external), escape,
               photons_per_watt(omega_real, kappa, first_port) if first_port else 0.0, budget['budget_residual']]
        row += [_rate_hz(budget['kappa_ports'][name]) for name in ports]
        row += [budget['kappa_ports'][name] / kappa if kappa != 0.0 else 0.0 for name in ports]
        row += [_rate_hz(budget['kappa_regions'][name]) for name in regions]
        row += [budget[key] for key, _ in extra_columns]
        rows.append(row)
        notes.extend(budget['notes'])
    return {'kind': 'table', 'columns': columns, 'units': units, 'rows': rows, 'ports': ports, 'regions': regions,
            'target_offset': [budget['target_offset'] for budget in budgets], 'notes': notes,
            'budget_tolerance': LOSS_BUDGET_TOLERANCE, 'port_overcount_tolerance': PORT_OVERCOUNT_TOLERANCE}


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
    """Warning when the study does not eigen-solve the physics; info for a mixed eigen factorization (vector
    accuracy ~1e-6: budget_residual ~1e-6 x 2 Q)."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if not eigen_solved(vctx.spec, physics_spec.name):
        issues.append(Issue('warning', path, f"loss_budget is filled only by an {EIGENFREQUENCY_STUDY} study or as the "
                                             f"optical physics of an {' / '.join(OPTOMECHANICAL_STUDIES)} study (this "
                                             f'model runs {vctx.study_type}): its result will be missing'))
    factorization = eigen_factorization(vctx.solvers(physics_spec))
    if factorization in MIXED_FACTORIZATIONS:
        issues.append(Issue('info', path, f"eigen factorization '{factorization}' stops the eigenvectors at ~1e-6: "
                                          'the budget_residual of a resonance grows to ~1e-6 x 2 Q (above the 1e-3 '
                                          'check from Q ~ 500, refused above 0.1); a double factorization converges '
                                          'them to round-off'))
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
    'frequency / the matching linewidth (inf for a zero one); escape_efficiency = linewidth_ports / linewidth; '
    'photons_per_watt = kappa_ex / (hbar omega (kappa / 2)^2) [1/W] on resonance through the first port (0 without '
    f'ports); budget_residual = |kappa - sum of the parts| / kappa (checked <= {LOSS_BUDGET_TOLERANCE:g} by the '
    "conservation check 'resonance_loss_budget')")


# ---- loss_budget: em_fdfd_ez / em_fdfd_hz (tensor grids) ----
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
    'because the budget error is ~ vector error x 2 Q; a resonance with budget_residual above 0.1 stops the run. '
    'Tensor grids only (triangles: resonance_table Q only).')
_FDFD_LOSS_BUDGET_SUMMARY = (
    'Splits the loss of each resonance into its causes: light absorbed in the materials, light leaving through each '
    'waveguide port and light radiated away. The parts add up to the linewidth of the resonance, which the table '
    'checks; it also gives the share escaping into the ports and the photons stored per watt sent in.')


def fdfd_loss_budget_feature():
    """FeatureType 'loss_budget' of em_fdfd_ez / em_fdfd_hz (tensor grids)."""
    return FeatureType(LOSS_BUDGET_FEATURE, 'Loss budget', 'monitor', None, params=_FDFD_LOSS_BUDGET_PARAMS,
                       result_kind='table', description=_FDFD_LOSS_BUDGET_DESCRIPTION,
                       summary=_FDFD_LOSS_BUDGET_SUMMARY, apply=_apply_fdfd_loss_budget, result=_eigen_result,
                       validate=_validate_fdfd_loss_budget, memory_estimate=_fdfd_loss_budget_memory)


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
    'eps0 / 2 Re sum V eps |E|^2 x ring_angle(m) (2 pi at m = 0, pi for the cos(m phi) standing wave) [J]. Tensor '
    'grids only.')


def bor_loss_budget_feature():
    """FeatureType 'loss_budget' of em_fdfd_bor (tensor grids, no ports)."""
    return FeatureType(LOSS_BUDGET_FEATURE, 'Loss budget', 'monitor', None, params=(_MAX_RESONANCES_PARAM,),
                       result_kind='table', description=_BOR_LOSS_BUDGET_DESCRIPTION,
                       summary='Splits the loss of each resonance of the rotationally symmetric resonator into light '
                               'absorbed in the materials and light radiated away; the parts add up to the '
                               'linewidth, which the table checks.',
                       apply=_apply_bor_loss_budget, result=_bor_result, validate=_eigen_study_issues_validate,
                       memory_estimate=_bor_loss_budget_memory)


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
