"""Model definition of the NLFD-chi physics type 'em_fdfd_nonlinear' (registry-discovered): harmonic channels, chi(2)
/ chi(3) media, the em_fdfd_ez / _hz sources and monitors re-registered per channel, validation, memory estimate,
register."""
# Channel features wrap the FeatureTypes of EM_FDFD_EZ / EM_FDFD_HZ (apply, validate, result) on solver.channel(name):
# their params are the union of both polarisations plus 'channel', and the FDFD callbacks see a physics view holding
# only that channel's features and a feature view holding only their own params. Linear solver: the 'linear' role
# (sparse_direct, one runtime shared by every channel, each channel keeping its own factor) with the FDFD checks
# (definition_fdfd.direct_solver_issues).
import math
import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

from ...core import time_estimate as te
from ...core.constants import C0, ETA0, FACES
from ...core.design_density import OBJECTIVE_FEATURE_TYPES
from ...core.memory_estimate import (BOOL_BYTES, COMPLEX64_BYTES, COMPLEX128_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     SOLVER_ITEM_PREFIX, MemoryEstimate, combine)
from ...core.mirror import MIRROR_SIGNS
from ...core.solve_method import HeldObject
from ...model.definition_helpers import (DIRECT_LINEAR_ROLE, optimization_evaluations, resolved_back_end,
                                         selected_material_data)
from ...model.expressions import is_identifier
from ...model.geometry import bounding_box, expand_entities
from ...model.schema import (NONLINEAR_STUDY, OPTIMIZATION_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path,
                             resolve_values, solver_backend)
from ...model.shape_contact import contact_of
from ...model.varied_values import stays_idle
from ...solvers.direct_estimates import CUDSS_REFACTOR_PHASE
from ...solvers.host_direct import HOST_DIRECT_BACK_ENDS
from ...solvers.sparse_direct import RECYCLE_MAX_ITERATIONS, expected_back_end
from ..em.definition_common import (EM_FAMILY, em_material_params, em_unset_values, make_validate_physics,
                                    quasi_static_domain_requirements, source_slot_docs, write_dispersive_materials)
from ..em.definition_bloch import is_fdfd_port_feature
from ..em.definition_conducting_sheet import sheet_conductivity_from_values
from ..em.definition_design import design_region_feature
from ..em.definition_fdfd import EM_FDFD_EZ, EM_FDFD_HZ, direct_solver_issues, fdfd_assembly_ops
from ..em.definition_feature_validation import bloch_period_line_issues, conducting_sheet_line_issues
from ..em.library_nonlinear import (MATERIAL_CHOICE, check_library_data, validated_library_values, with_library_chi2,
                                    with_library_chi3, with_library_raman)
from ..em.materials import EM_MATERIAL_SCHEMAS, GYRATION_Z
from ..em.memory_estimates import ASSEMBLY_PHASE, designs_mixture, fdfd_memory_estimate, retune_items, tuned_solves
from ..em.placement import PERMITTIVITY_SLOTS
from .adjoint import ADJOINT_MAX_PRODUCTS
from .channel_rerun import follow_channel_wavelengths
from .continuation import SWEEP_BUFFERS
from .definition_continuation import POWER_SWEEP, sweep_values, sweep_work
from .definition_design import (DESIGN_RESPONSE_PARAMS, POLING_DESIGN, design_response, follows_design,
                                with_design_response, with_sheet_checks)
from .definition_goals import NONLINEAR_OPTICS_GOALS
from .definition_raman import RAMAN_NEEDS_INDEX, RAMAN_PARAMS, instantaneous_chi3, raman_issues, raman_response
from .definition_sheets import SHEET_NONLINEARITY, SURFACE_CHI2, sheet_mixing_tensors
from .depletion import DEPLETION_WARN_SHARE
from .iteration import ANDERSON_GRAM_CHUNK, GMRES_MAX_ITERATIONS, GMRES_RESTART, ITERATION_METHODS, NEWTON_BUFFERS
from .media import CarrierModel
from .media_params import (CHI3_RATIOS, CLASS_CHOICES, CLASS_FROM_MATERIAL_HELP, CLASS_LABELS, GENERAL, ORIENTED,
                           STRENGTH_FROM_MATERIAL_HELP, STRENGTH_LABELS, TENSOR_CHOICES, TENSOR_GENERAL_HELP,
                           TENSOR_LABELS, chi3_in_crystal_axes)
from .mixing import (POLARIZATIONS, ChannelSpec, MediumTensor, build_mixing_table, describe_mixing,
                     inexact_term_issues, resolve_channels, solve_order, source_text)
from .renderer import NONLINEAR_FIELD_INFOS
from .solve_method import (ADJOINT_GRADIENTS_ITEM, ANDERSON_SWEEPS_ITEM, CHANNEL_ASSEMBLY_ITEM, CHANNEL_SOLVES_ITEM,
                           DENSITIES_ITEM, DEPLETED_ADJOINT_ITEM, KERR_RECYCLED_ITEM, KERR_REFACTORED_ITEM,
                           NEWTON_PRODUCTS_ITEM, RECYCLED_ITERATIONS_ITEM, nonlinear_method)
from .solver import COUPLING_MODES, NonlinearHarmonicPhysics
from .tensors import (CRYSTAL_CLASSES, CUT_ROTATIONS, chi2_from_voigt, chi3_from_n2_beta, euler_rotation,
                      kleinman_asymmetry, n2_beta_from_chi3, rotate_tensor, voigt_matrix)

TYPE_NAME = 'em_fdfd_nonlinear'
_CHANNEL_FEATURE = 'harmonic_channel'
_CHI2_FEATURE = 'chi2_medium'
_CHI3_FEATURE = 'chi3_medium'
_CARRIER_COUPLING = 'semiconductor_em_free_carriers'   # coupling.definitions_two_photon (not imported here)
_MEDIUM_ORDERS = {_CHI2_FEATURE: 2, _CHI3_FEATURE: 3}
_PORT_FEATURES = ('mode_source', 'mode_monitor')   # their slab modes miss the Kerr permittivity
_ANDERSON_BUFFERS = 5   # complex128 store-size vectors besides the complex64 2 x depth history (iteration
#                         ANDERSON_HISTORY_DTYPE): x, f, previous x / f, the mix; + one float32 (2 N) history product
_KERR_ARRAYS = {'ez': 2, 'hz': 8}   # full-grid complex128 arrays of one KerrOperatorTerm update (upper bound)
_ADJOINT_BUFFERS = 5   # store-size vectors of adjoint.depleted_cotangents besides the GMRES basis: rhs, solution,
#                        the scaled product copy, its pack and the difference
_SHEET_FEATURE = 'conducting_sheet'   # acts on every channel, like pec_domain (a sheet exists at every frequency)
_FDFD_TYPES = {'ez': EM_FDFD_EZ, 'hz': EM_FDFD_HZ}
# em_fdfd_ez / _hz features copied per channel (resonance_table / effective_index / phase change / focused_beam are not
# offered: an unknown-feature error; focused_beam is the brillouin_scattering illumination, whose drive contract reads
# one FDFDPhysics; design_region acts on the shared arrays, not per channel)
_CHANNEL_FEATURE_NAMES = ('point_source', 'line_source', 'gaussian_beam', 'plane_wave_tfsf', 'mode_source',
                          'field_probe', 'flux_monitor', 'mode_monitor', 'far_field', *OBJECTIVE_FEATURE_TYPES)
# channel source params that follow a reused sweep build (Param.follows_parameters): the FDFD source re-set in place by
# its set_amplitude(*values of its amplitude_params) (fdfd_sources / fdfd_ports phasors; point_source: the names of every
# excitation, the built phasor follows its own). A new entry needs such an in-place setter, never a rebuilt source: the
# channel's source list and the nonlinear phasors hold the object.
_FOLLOWING_SOURCE_PARAMS = {'line_source': ('amplitude', 'phase'), 'gaussian_beam': ('amplitude', 'phase'),
                            'point_source': ('current', 'magnetic_current', 'dipole_moment', 'phase'),
                            'plane_wave_tfsf': ('amplitude', 'phase'), 'mode_source': ('power', 'phase')}
_SLOT_ARRAYS = {**PERMITTIVITY_SLOTS['ez'], **PERMITTIVITY_SLOTS['hz']}
_LOW_ORDER_INFO_TERMS = 3   # near misses / off-set products listed by validation
_DENSITY_TRANSIENT_ARRAYS = 3   # complex128 full-grid temporaries of one density evaluation (box products, magnitude)
_ABSOLUTE_AMPLITUDE_TEXT = 'Amplitudes are absolute: the nonlinear response scales as P ~ E^n.'
_UNDEPLETED_WARN_RATIO = 0.3   # generated / weakest source field estimate above which undepleted is doubtful
_AMPLITUDE_PARAMS = {'line_source': 'amplitude', 'gaussian_beam': 'amplitude', 'plane_wave_tfsf': 'amplitude'}
_POWER_PARAMS = {'mode_source': 'power'}   # W/m: peak |E| <= sqrt(4 eta0 P / lambda) (mode width >= lambda / (2 n))


# ---- channels (CPU; validation, memory estimate and create share them) ----
def _enabled_features(physics_spec, feature_type):
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == feature_type]


def _has_objective(physics_spec) -> bool:
    return any(_enabled_features(physics_spec, name) for name in OBJECTIVE_FEATURE_TYPES)


def _channel_specs(physics_spec, parameters):
    """mixing.ChannelSpec of every enabled harmonic_channel feature (name = feature name); ValueError on bad values."""
    specs = []
    for feature in _enabled_features(physics_spec, _CHANNEL_FEATURE):
        values = resolve_values(HARMONIC_CHANNEL_PARAMS, feature.params if isinstance(feature.params, dict) else {},
                                parameters)
        by_wavelength = values['definition'] == 'wavelength'
        specs.append(ChannelSpec(feature.name, values['polarization'],
                                 wavelength=values['wavelength'] if by_wavelength else None,
                                 combination=None if by_wavelength else values['combination'],
                                 bloch_k=(float(values['bloch_kx']), float(values['bloch_ky'])) if by_wavelength
                                 else (0.0, 0.0)))
    return specs


def _model_channels(physics_spec, parameters):
    """(resolved channels tuple, None) or (None, error text) of the physics' harmonic_channel features."""
    try:
        channels, _ = resolve_channels(_channel_specs(physics_spec, parameters))
    except ValueError as exc:
        return None, str(exc)
    return channels, None


def _channel_wavelengths(spec, physics_spec, settings_values, parameters, registry):
    """Vacuum wavelengths [m] of the channels (the solved_wavelengths hook of make_validate_physics), None on errors."""
    channels, _ = _model_channels(physics_spec, parameters)
    return [2.0 * math.pi * C0 / channel.omega for channel in channels] if channels else None


def _shortest_channel_wavelength(spec, physics_spec, settings_values, parameters, registry):
    """PhysicsType.shortest_wavelength: the shortest channel wavelength (auto mesh), None when channels fail."""
    wavelengths = _channel_wavelengths(spec, physics_spec, settings_values, parameters, registry)
    return min(wavelengths) if wavelengths else None


def _channel_names(physics_spec):
    """Channel names of the enabled harmonic_channel features without resolving them ('both' -> _ez, _hz)."""
    names = []
    for feature in _enabled_features(physics_spec, _CHANNEL_FEATURE):
        params = feature.params if isinstance(feature.params, dict) else {}
        if params.get('polarization') == 'both':
            names.extend(f'{feature.name}_{polarization}' for polarization in ('ez', 'hz'))
        else:
            names.append(feature.name)
    return names


# ---- chi(2) media ----
def chi2_tensor(values):
    """(3, 3, 3) chi(2) [m/V] in model axes of resolved chi2_medium values (crystal class d_il, cut / Euler rotation)."""
    crystal_class = values['crystal_class']
    coefficients = {name: float(values[name]) for name in CRYSTAL_CLASSES[crystal_class]}
    return rotate_tensor(chi2_from_voigt(voigt_matrix(crystal_class, coefficients)), _rotation(values))


def _medium_features(physics_spec):
    """Enabled chi2_medium and chi3_medium features."""
    return [feature for feature in physics_spec.features if feature.enabled and feature.type in _MEDIUM_ORDERS]


def _raw_flag(feature, name):
    """A bool param of a feature as written (False when absent or not a dict)."""
    return bool(feature.params.get(name)) if isinstance(feature.params, dict) else False


def _coupled_carriers(context):
    """Whether an enabled coupling gives this physics the carriers of a semiconductor (coupled_carriers; estimates)."""
    return any(coupling.enabled and coupling.type == _CARRIER_COUPLING and coupling.target == context.physics_spec.name
               for coupling in context.spec.couplings)


def _with_free_carriers(physics_spec, context):
    """Whether free-carrier terms act on every channel in pump_depleted: a chi3 medium's own or a coupling's."""
    return _coupled_carriers(context) or any(_raw_flag(feature, 'free_carriers')
                                             for feature in _enabled_features(physics_spec, _CHI3_FEATURE))


def _media_tensors(vctx_values, physics_spec, channels, spec):
    """[MediumTensor] of the enabled chi2 / chi3 media and nonlinear sheets whose values resolve (vctx_values(params,
    raw) -> dict | None; library data of the ModelSpec `spec` filled in; chi3 n2 / beta at n0 = background_index or 1 (a
    direct chi3 unscaled, as the build), the reference omega from `channels` when not given). A medium whose tensor or
    library data fail is left out: its own validate reports it."""
    media = []
    for feature in _medium_features(physics_spec):
        raw = feature.params if isinstance(feature.params, dict) else {}
        if feature.type == _CHI2_FEATURE:
            values = vctx_values(CHI2_MEDIUM_PARAMS, raw)
            if values is not None:
                try:
                    tensor = chi2_tensor(with_library_chi2(spec, feature.selection, values))
                except ValueError:
                    continue
                media.append(MediumTensor.from_tensor(feature.name, 2, tensor))
            continue
        values = vctx_values(CHI3_MEDIUM_PARAMS, raw)
        if values is not None and channels:
            try:
                values = with_library_raman(spec, feature.selection, with_library_chi3(spec, feature.selection, values))
                omega = medium_reference_omega(values, channels)
                tensor, raman = chi3_tensor(values, omega), chi3_raman(values, omega)
            except ValueError:
                continue
            n0 = (values['background_index'] if values['strength'] == 'n2_beta'
                  and values['background_index'] is not None else 1.0)
            medium = MediumTensor.from_tensor(feature.name, 3, tensor * n0 ** 2, chi3_process_scales(values))
            media.append(medium if raman is None else replace(medium, raman=raman.scaled(n0 ** 2)))
    return media + sheet_mixing_tensors(vctx_values, physics_spec)   # the solver's order: media, then sheets


# ---- chi(3) media ----
def medium_reference_omega(values, channels):
    """omega [rad/s] of a medium's reference: chi(3) the n2 / beta conversion, the Miller reference (SPM) and the
    carrier coefficients; chi(2) the pump of the SHG process its d coefficients hold for (Miller's rule):
    reference_wavelength, else the first input channel."""
    if values.get('reference_wavelength') is not None:
        return 2.0 * math.pi * C0 / values['reference_wavelength']
    return next(channel.omega for channel in channels if channel.rank == 0)


def chi3_process_scales(values):
    """((process, factor), ...) of the per-process chi3 factors (THG / TFG thg_scale, FWM fwm_scale)."""
    return (('THG', values['thg_scale']), ('TFG', values['thg_scale']), ('FWM', values['fwm_scale']))


def chi3_xxxx(values, reference_omega, background_index=1.0):
    """Complex chi_xxxx [m^2/V^2] of resolved chi3_medium values (n2 / beta at n0 = background_index, or direct)."""
    if values['strength'] == 'chi3':
        return complex(values['chi3_real'], values['chi3_imag'])
    return chi3_from_n2_beta(values['n2'], values['tpa_beta'], background_index, reference_omega)


def chi3_tensor(values, reference_omega):
    """(3, 3, 3, 3) instantaneous chi(3) [m^2/V^2] in model axes (n2 / beta with n0 = 1: the solver scales by n0^2 per
    cell)."""
    tensor = chi3_in_crystal_axes(values, instantaneous_chi3(values, chi3_xxxx(values, reference_omega)))
    return tensor if values['tensor'] == 'isotropic' else rotate_tensor(tensor, _rotation(values))


def chi3_raman(values, reference_omega):
    """raman.RamanResponse beside chi3_tensor (same scale and axes) or None; ValueError for values that make none."""
    return raman_response(values, chi3_xxxx(values, reference_omega), reference_omega,
                          None if values['tensor'] == 'isotropic' else _rotation(values))


def _rotation(values):
    if values['orientation'] == 'euler':
        return euler_rotation(values['euler_alpha'], values['euler_beta'], values['euler_gamma'])
    return CUT_ROTATIONS[values['orientation']]


def _input_wavelengths(channels):
    """Vacuum wavelengths [m] of the input channels."""
    return [2.0 * math.pi * C0 / channel.omega for channel in channels if channel.rank == 0]


def _apply_chi3_medium(ctx, solver, feature_spec, values, selection):
    if values['strength'] == MATERIAL_CHOICE:
        check_library_data(ctx, feature_spec.selection, 3, _input_wavelengths(solver.channels))
        values = with_library_chi3(ctx.spec, feature_spec.selection, values)
    values = with_library_raman(ctx.spec, feature_spec.selection, values)
    mask = ctx.domain_mask(selection.entities)
    reference_omega = medium_reference_omega(values, solver.channels)
    raman = chi3_raman(values, reference_omega)
    background_index = values['background_index']

    def index_squared():
        return (background_index ** 2 if background_index is not None
                else solver.background_index_squared(reference_omega))

    scale = index_squared() if values['strength'] == 'n2_beta' else None
    carriers = carrier_index_squared = None
    if values['free_carriers'] and values['carrier_lifetime'] > 0.0:
        carriers = CarrierModel(lifetime=float(values['carrier_lifetime']),
                                fcd_coefficient=float(values['fcd_coefficient']),
                                fca_cross_section=float(values['fca_cross_section']), reference_omega=reference_omega)
        carrier_index_squared = scale if scale is not None else index_squared()
    solver.add_bulk_medium(feature_spec.name, 3, chi3_tensor(values, reference_omega), mask, cell_scale=scale,
                           process_scales=chi3_process_scales(values),
                           miller_reference_omega=reference_omega if values['miller_scaling'] else None,
                           carriers=carriers, carrier_index_squared=carrier_index_squared,
                           design=design_response(values, reference_omega if background_index is None else None,
                                                  index_scaled=scale is not None))
    if raman is not None:
        solver.set_raman_response(feature_spec.name, raman)
    return None


def _complex_text(value):
    """'a + bj' / 'a - bj' of a complex value (4 significant digits each)."""
    return f'{value.real:.4g} {"-" if value.imag < 0 else "+"} {abs(value.imag):.4g}j'


def _validate_chi3_medium(vctx, physics_spec, feature_spec, values):
    """Library data and their checks (strength 'material'); error for a bad component table; warning for chi3 = 0; info
    with chi_xxxx and its n2 / beta (or the per-cell n0 rule) at the reference, the per-process / Miller factors and the
    free carriers (warnings: no lifetime, no TPA)."""
    path = feature_path(physics_spec, feature_spec)
    channels, _ = _model_channels(physics_spec, vctx.parameters)
    asked_raman = values['raman']
    values, issues = validated_library_values(
        vctx.spec, path, feature_spec.selection, values, 3, _input_wavelengths(channels or ()),
        rescaled=values['miller_scaling'], replaced={'background_index': None, 'reference_wavelength': None})
    if values is None or not channels:
        return issues
    omega = medium_reference_omega(values, channels)
    wavelength_nm = 2.0 * math.pi * C0 / omega * 1e9
    n0 = values['background_index']
    chi_xxxx = chi3_xxxx(values, omega, 1.0 if n0 is None else n0)
    try:
        values = with_library_raman(vctx.spec, feature_spec.selection, values)
        tensor, raman = chi3_tensor(values, omega), chi3_raman(values, omega)
    except ValueError as exc:
        return issues + [Issue('error', path, str(exc))]
    if raman is None and not abs(tensor).max() > 0.0:
        if not stays_idle(vctx, feature_spec.params, ('n2', 'tpa_beta', 'chi3_real', 'chi3_imag')):
            return issues
        return issues + [Issue('warning', path, 'chi3 is 0 (n2 = tpa_beta = 0, chi3_real = chi3_imag = 0, or ratios of '
                                                '0): the medium couples nothing')]
    if values['strength'] == 'chi3':
        text = f'chi_xxxx = {_complex_text(chi_xxxx)} m^2/V^2'
        if n0 is not None:
            n2, beta = n2_beta_from_chi3(chi_xxxx, n0, omega)
            text += f' (n2 = {n2:.4g} m^2/W, tpa_beta = {beta:.4g} m/W at n0 = {n0:g}, {wavelength_nm:.4g} nm)'
    elif n0 is None:
        text = (f'chi_xxxx = n0^2 x {_complex_text(chi_xxxx)} m^2/V^2 with n0 = Re sqrt(eps_r) of each cell at '
                f'{wavelength_nm:.4g} nm (evaluated at build)')
    else:
        text = f'chi_xxxx = {_complex_text(chi_xxxx)} m^2/V^2 (n0 = {n0:g}, {wavelength_nm:.4g} nm)'
    scales = {'THG / TFG': values['thg_scale'], 'FWM': values['fwm_scale']}
    scaled = {process: scale for process, scale in scales.items() if scale != 1.0}
    process_text = ('one chi3 for every process (THG, SPM, FWM)' if not scaled else
                    'per-process chi3 (each with its back-action): '
                    + ', '.join(f'{process} x {scale:g}' for process, scale in scaled.items()))
    if values['miller_scaling']:
        process_text += (f"; Miller's rule relative to SPM at {wavelength_nm:.4g} nm (chi1 per channel evaluated at "
                         'build, the run log lists the scaled factors)')
    issues.append(Issue('info', path, f'{text}; {process_text}'))
    if raman is not None:
        settings = vctx.values(_SETTINGS, physics_spec.settings)
        medium = replace(MediumTensor.from_tensor(feature_spec.name, 3, tensor, chi3_process_scales(values)),
                         raman=raman)
        issues.extend(raman_issues(vctx.spec, path, feature_spec.selection, asked_raman, values, channels, medium,
                                   chi3_xxxx(values, omega).real,
                                   settings is None or settings['coupling_mode'] == 'pump_depleted'))
    if values['tensor'] == GENERAL and kleinman_asymmetry(tensor) > 1e-12:
        issues.append(Issue('info', path, 'the chi3 components break Kleinman (full permutation) symmetry, i.e. '
                                          'chi_ijkl differs from chi_jikl: the power exchange identity (scalar '
                                          'power_exchange_imbalance) is then inexact for THG and FWM'))
    absorbing = bool(tensor.imag.any())
    if absorbing:
        issues.append(Issue('info', path, 'Im chi3 < 0 (two-photon absorption): pump_depleted SPM / XPM / FWM / THG absorb '
                                          '(scalar nonlinear_absorption; q_abs of the channels with the picard '
                                          'iteration), and the power exchange identity is no longer 0'))
    if values['free_carriers']:
        if values['carrier_lifetime'] <= 0.0:
            if stays_idle(vctx, feature_spec.params, ('carrier_lifetime',)):
                issues.append(Issue('warning', path, 'free_carriers is on but carrier_lifetime is 0: no carriers'))
        elif not absorbing:
            if stays_idle(vctx, feature_spec.params, ('tpa_beta', 'chi3_imag')):
                issues.append(Issue('warning', path, 'free_carriers needs two-photon absorption (tpa_beta > 0 or '
                                                     'chi3_imag < 0): without it no carriers are generated'))
        else:
            issues.append(Issue('info', path, f"free carriers: lifetime {values['carrier_lifetime']:.3g} s, dn = "
                                              f"-{values['fcd_coefficient']:.3g} N, alpha = "
                                              f"{values['fca_cross_section']:.3g} N at {wavelength_nm:.4g} nm, "
                                              'x (lambda / reference)^2 per channel; pump_depleted only'))
    return issues


_CARRIER_BOX_BYTES = FLOAT64_BYTES + BOOL_BYTES + 6 * COMPLEX128_BYTES   # N, G > 0, Kerr densities / temporaries


def _chi3_memory_estimate(values, n_selected_cells, mesh):
    """float32 cell factor (and carrier n0) on the selection's bounding box; mask, n0^2 (complex eps) temporaries;
    free carriers: N, its mask and the per-target Kerr densities on the box (run items)."""
    box_cells, n_cells = int(n_selected_cells), int(mesh.n_cells)
    carriers = bool(values.get('free_carriers'))
    items = [('chi3 cell factor (float32, box)', FLOAT32_BYTES * box_cells)]
    if carriers:
        items.append(('free-carrier n0 (float32, box)', FLOAT32_BYTES * box_cells))
    return MemoryEstimate.from_items(items, build_extra=(BOOL_BYTES + FLOAT32_BYTES + 2 * COMPLEX128_BYTES) * n_cells
                                     + 12 * box_cells,
                                     run_items=[('free carriers (N, generation mask, Kerr densities on the box)',
                                                 _CARRIER_BOX_BYTES * box_cells if carriers else 0)])


def _apply_chi2_medium(ctx, solver, feature_spec, values, selection):
    if values['crystal_class'] == MATERIAL_CHOICE:
        check_library_data(ctx, feature_spec.selection, 2, c_axis=_rotation(values)[:, 2])
        values = with_library_chi2(ctx.spec, feature_spec.selection, values)
    mask = ctx.domain_mask(selection.entities)
    poling = ctx.eval_field(values['poling'], mask=mask)
    if not hasattr(poling, 'shape'):   # a constant sign: unpoled, or inverted everywhere
        poling = None if poling >= 0.0 else mask * -1.0   # -1 on the selection (outside: masked off)
    miller = medium_reference_omega(values, solver.channels) if values['miller_scaling'] else None
    solver.add_bulk_medium(feature_spec.name, 2, chi2_tensor(values), mask, poling, miller_reference_omega=miller,
                           design=design_response(values))
    return None


def _validate_chi2_medium(vctx, physics_spec, feature_spec, values):
    """Library data and their checks (crystal_class 'material'); warning for an all-zero tensor; info when the
    coefficients break Kleinman symmetry (power identity inexact) and on Miller's rule."""
    path = feature_path(physics_spec, feature_spec)
    channels, _ = _model_channels(physics_spec, vctx.parameters)
    values, issues = validated_library_values(
        vctx.spec, path, feature_spec.selection, values, 2, _input_wavelengths(channels or ()),
        c_axis=_rotation(values)[:, 2], rescaled=values['miller_scaling'],
        replaced={'reference_wavelength': None} if values['miller_scaling'] else {})
    if values is None:
        return issues
    tensor = chi2_tensor(values)
    if not abs(tensor).max() > 0.0:
        if not stays_idle(vctx, feature_spec.params, CRYSTAL_CLASSES[values['crystal_class']]):
            return issues
        return issues + [Issue('warning', path, f"every d coefficient of crystal class {values['crystal_class']} is "
                                                '0: the medium couples nothing')]
    asymmetry = kleinman_asymmetry(tensor)
    if asymmetry > 1e-12:
        issues.append(Issue('info', path, f'the d coefficients break Kleinman (full permutation) symmetry by '
                                          f'{asymmetry:.3g} relative: the power exchange identity (scalar '
                                          'power_exchange_imbalance) is then inexact, which is physical (dispersive '
                                          'chi2), not a solver error'))
    if values['miller_scaling'] and channels:
        wavelength_nm = 2.0 * math.pi * C0 / medium_reference_omega(values, channels) * 1e9
        issues.append(Issue('info', path, f"Miller's rule: d holds for SHG of {wavelength_nm:.4g} nm; every process is "
                                          'scaled by chi1(w3) chi1(w1) chi1(w2) / chi1(2 w_r) chi1(w_r)^2 (chi1 = Re '
                                          'eps - 1 of the medium cells, evaluated at build; the run log lists the '
                                          'factors; power_exchange_imbalance no longer ~0)'))
    return issues


def _chi2_memory_estimate(values, n_selected_cells, mesh):
    """int8 cell sign on the selection's bounding box; the fresh domain mask, poling values and sign temporaries."""
    box_cells, n_cells = int(n_selected_cells), int(mesh.n_cells)
    return MemoryEstimate.from_items((('chi2 poling sign (int8, box)', box_cells),),
                                     build_extra=(BOOL_BYTES + FLOAT32_BYTES) * n_cells + 10 * box_cells)


# ---- channel features (FDFD feature per channel) ----
@dataclass(frozen=True, eq=False)
class ChannelFeature:
    """Runtime object of a channel feature: the channel name and the FDFD feature object on that channel."""
    channel: str
    target: object


def _fdfd_feature(polarization, name):
    return _FDFD_TYPES[polarization].feature_type(name)


def _fdfd_param_names(polarization, name):
    return frozenset(param.name for param in _fdfd_feature(polarization, name).params)


def _other_polarization(polarization):
    return 'hz' if polarization == 'ez' else 'ez'


def _merged_text(ez_text, hz_text, separator=' '):
    return ez_text if ez_text == hz_text else f'E_z channels: {ez_text}{separator}H_z channels: {hz_text}'


_CLAUSE_END = re.compile(r'(?<=[.;:]) ')   # _clauses: split after a full stop, semicolon or colon


def _clauses(text):
    """text split after '. ', '; ' and ': ' into clauses (each keeps its punctuation), never inside parentheses."""
    clauses, current = [], ''
    for part in _CLAUSE_END.split(text):
        current = f'{current} {part}' if current else part
        if current.count('(') == current.count(')'):
            clauses.append(current)
            current = ''
    if current:
        clauses.append(current)
    return clauses


def _merged_help(ez_text, hz_text):
    """One help / description for both polarisations: clauses the two texts share (in order, a clause diff) are
    printed once; each run that differs becomes 'E_z channels: <ez run> H_z channels: <hz run>' in place (a side
    without a run reads 'only')."""
    if ez_text == hz_text:
        return ez_text
    ez_parts, hz_parts = _clauses(ez_text), _clauses(hz_text)
    pieces = []
    for tag, ez_lo, ez_hi, hz_lo, hz_hi in SequenceMatcher(None, ez_parts, hz_parts, autojunk=False).get_opcodes():
        ez_run, hz_run = ' '.join(ez_parts[ez_lo:ez_hi]), ' '.join(hz_parts[hz_lo:hz_hi])
        if tag == 'equal':
            pieces.append(ez_run)
        elif not hz_run:
            pieces.append(f'E_z channels only: {ez_run}')
        elif not ez_run:
            pieces.append(f'H_z channels only: {hz_run}')
        else:
            pieces.append(f'E_z channels: {ez_run} H_z channels: {hz_run}')
    return ' '.join(pieces)


def _merged_param(ez_param, hz_param):
    """One Param for both polarisations: help / tip per polarisation; differing choices united, default None = the
    channel's out-of-plane field (field_probe component)."""
    if ez_param == hz_param:
        return ez_param
    merged = replace(ez_param, help=_merged_help(ez_param.help, hz_param.help),
                     tip=_merged_text(ez_param.tip, hz_param.tip, '\n\n'))
    if ez_param.choices != hz_param.choices:
        merged = replace(merged, choices=tuple(dict.fromkeys(ez_param.choices + hz_param.choices)), default=None,
                         optional=True, choice_labels=tuple(dict.fromkeys(ez_param.choice_labels
                                                                          + hz_param.choice_labels)),
                         help=f"Empty (default) = the channel's out-of-plane field ({ez_param.default} or "
                              f'{hz_param.default}). {merged.help}')
    return merged


_CHANNEL_PARAM = Param(
    'channel', 'str', '', label='Channel',
    help='harmonic_channel feature name this feature acts on (a polarization both channel: <name>_ez or <name>_hz). '
         'Its polarisation picks the em_fdfd_ez or em_fdfd_hz form; params of the other form are ignored (warning).',
    tip='Harmonic channel (wavelength) this source or monitor belongs to: the name of a harmonic channel.\n\n'
        "A channel with both polarisations is split into '<name>_ez' and '<name>_hz'; pick one of those.")


def _channel_feature_params(name):
    """'channel' + the union of the em_fdfd_ez / _hz params of feature `name` (shared ones merged)."""
    ez_params = {param.name: param for param in _fdfd_feature('ez', name).params}
    hz_params = {param.name: param for param in _fdfd_feature('hz', name).params}
    merged = []
    for param_name in dict.fromkeys((*ez_params, *hz_params)):
        ez_param, hz_param = ez_params.get(param_name), hz_params.get(param_name)
        if hz_param is None:
            merged.append(replace(ez_param, help=f'E_z channels only: {ez_param.help}'))
        elif ez_param is None:
            merged.append(replace(hz_param, help=f'H_z channels only: {hz_param.help}'))
        else:
            merged.append(_merged_param(ez_param, hz_param))
    following = _FOLLOWING_SOURCE_PARAMS.get(name, ())
    merged = [replace(param, follows_parameters=True) if param.name in following else param for param in merged]
    return (_CHANNEL_PARAM,) + tuple(merged)


def _channel_values(values, polarization, name):
    """Resolved values restricted to the FDFD params of `polarization`, field_probe component None -> out of plane."""
    own = {key: value for key, value in values.items() if key in _fdfd_param_names(polarization, name)}
    if 'component' in own and own['component'] is None:
        own['component'] = polarization
    return own


def _channel_feature_spec(feature_spec, polarization, name):
    """Feature spec view with only the FDFD params of `polarization` (FDFD callbacks resolve their own params)."""
    params = feature_spec.params if isinstance(feature_spec.params, dict) else {}
    names = _fdfd_param_names(polarization, name)
    return replace(feature_spec, params={key: value for key, value in params.items() if key in names})


def _channel_physics_view(physics_spec, channel_name):
    """Physics spec view holding the non-channel features and the channel features of `channel_name` only (TFSF /
    mode-source interface checks of one channel)."""
    def on_channel(feature):
        params = feature.params if isinstance(feature.params, dict) else {}
        return feature.type not in _CHANNEL_FEATURE_NAMES or params.get('channel') == channel_name
    return replace(physics_spec, features=[feature for feature in physics_spec.features if on_channel(feature)])


def _channel_polarization(solver, channel_name):
    return solver.channels[solver.channel_index(channel_name)].polarization


def _make_channel_apply(name):
    def apply(ctx, solver, feature_spec, values, selection):
        channel = values['channel']
        polarization = _channel_polarization(solver, channel)
        fdfd_apply = _fdfd_feature(polarization, name).apply
        target = fdfd_apply(ctx, solver.channel(channel), _channel_feature_spec(feature_spec, polarization, name),
                            _channel_values(values, polarization, name), selection)
        if name in _FOLLOWING_SOURCE_PARAMS:   # a reused sweep build re-sets the source in place (no rebuild, kept factors)
            ctx.follow_parameters(feature_spec.params, values, target.amplitude_params,
                                  solver.source_amplitude_setter(target), solver, f"feature '{feature_spec.name}'")
        return ChannelFeature(channel, target)
    return apply


def _make_channel_result(name):
    def result(session, solver, feature_object, feature_spec, options):
        polarization = _channel_polarization(solver, feature_object.channel)
        fdfd_result = _fdfd_feature(polarization, name).result
        return fdfd_result(session, solver.channel(feature_object.channel),
                           feature_object.target, _channel_feature_spec(feature_spec, polarization, name), options)
    return result


def _make_channel_validate(name):
    def validate(vctx, physics_spec, feature_spec, values):
        """Channel exists; params of the other polarisation warned; the FDFD validate on the channel's view."""
        path = feature_path(physics_spec, feature_spec)
        channels, _ = _model_channels(physics_spec, vctx.parameters)
        if channels is None:
            return []   # reported at the physics
        by_name = {channel.name: channel for channel in channels}
        channel = by_name.get(values['channel'])
        if channel is None:
            return [Issue('error', path, f"channel {values['channel']!r} is not a harmonic channel of "
                                         f"'{physics_spec.name}'; channels: {', '.join(by_name)} (a polarization both "
                                         'channel is <name>_ez / <name>_hz)')]
        polarization = channel.polarization
        issues = []
        raw = feature_spec.params if isinstance(feature_spec.params, dict) else {}
        own_names = _fdfd_param_names(polarization, name)
        ignored = sorted(key for key in raw
                         if key in _fdfd_param_names(_other_polarization(polarization), name) and key not in own_names)
        if ignored:
            issues.append(Issue('warning', path, f"{', '.join(ignored)} belong to the {_other_polarization(polarization)} "
                                                 f"form of {name}; channel {channel.name} is {polarization}, so they "
                                                 'are ignored'))
        own_values = _channel_values(values, polarization, name)
        component_param = next((param for param in _fdfd_feature(polarization, name).params
                                if param.name == 'component'), None)
        if component_param is not None and own_values['component'] not in component_param.choices:
            issues.append(Issue('error', path, f"component {own_values['component']!r} is not a field of the "
                                               f"{polarization} channel {channel.name}; valid: "
                                               f"{', '.join(component_param.choices)}"))
            return issues
        fdfd_validate = _fdfd_feature(polarization, name).validate
        if fdfd_validate is not None:
            issues.extend(fdfd_validate(vctx, _channel_physics_view(physics_spec, channel.name),
                                        _channel_feature_spec(feature_spec, polarization, name), own_values))
        return issues
    return validate


def _channel_feature_type(name):
    """FeatureType `name` acting on one channel: the em_fdfd_ez / _hz feature by the channel's polarisation."""
    ez_type, hz_type = _fdfd_feature('ez', name), _fdfd_feature('hz', name)
    description = (f'em_fdfd_ez / _hz {name} on one harmonic channel (param channel) at its frequency. '
                   + _merged_help(ez_type.description, hz_type.description))
    if ez_type.category == 'source':
        description = f'{description} {_ABSOLUTE_AMPLITUDE_TEXT}'
    adjoint = name in OBJECTIVE_FEATURE_TYPES
    if adjoint:
        description = f'{description} {_CASCADE_ADJOINT_TEXT}'
    return FeatureType(name, ez_type.label, ez_type.category, ez_type.selection_kind,
                       params=_channel_feature_params(name), object_kinds=ez_type.object_kinds,
                       max_entities=ez_type.max_entities, requires_uniform_mesh=ez_type.requires_uniform_mesh,
                       result_kind=ez_type.result_kind, description=description,
                       summary=f'{ez_type.summary or ez_type.description} Acts on one harmonic channel.',
                       apply=_make_channel_apply(name),
                       result=_make_channel_result(name) if ez_type.result is not None else None,
                       validate=_make_channel_validate(name),
                       memory_estimate=None)   # adjoint_objective: the physics estimator (one cascade adjoint)


_CASCADE_ADJOINT_TEXT = (
    'Here eps_sensitivity is dJ/d eps of J summed over every channel\'s objectives through the coupled channels '
    '(undepleted: one transposed solve per channel in reverse order; pump_depleted: the transposed fixed point (I - '
    'T) nu = T(c) by real GMRES to the physics tolerance, then one gradient sweep, as accurate as that tolerance; '
    'a residual above 1e-4 is a run warning); '
    'nonlinear sources, back-action, SPM / XPM, sheet sites and free carriers (newton) back-propagated exactly; an '
    'isotropic change adds the eps_r, eps_xx, eps_yy terms. Not differentiated: pump_depleted picard with a chi3 '
    'medium (use newton) and an em_fdfd_hz eps_xy (error with a weighted objective; validation error in an '
    'optimization study). eps_sensitivity holds fixed: chi2 / chi3 / sheet tensors, poling, sheet sites, chi3 n0^2 / '
    'Miller factors (free carriers: where generation > 0); an optimization study adds dJ/d chi of the media that '
    'follow a density (design_response) and of a poling_design to the gradient of their densities.')


_CASCADE_ADJOINT_TEMPORARIES = 16   # complex128 full grids of cascade_sensitivity (adjoint source, adjoint, face terms,
                                    # P cotangents, the store cotangents of two hz channels; approximate)


def _apply_pec(ctx, solver, feature_spec, values, selection):
    solver.add_pec_region(ctx.domain_mask(selection.entities))
    return None


def _apply_conducting_sheet(ctx, solver, feature_spec, values, selection):
    """The em_fdfd_ez / _hz conducting_sheet on every channel (sigma_s evaluated at each channel's omega)."""
    for physics in solver.channel_physics:
        _fdfd_feature(physics.polarization, _SHEET_FEATURE).apply(ctx, physics, feature_spec, values, selection)
    return None


def _validate_conducting_sheet(vctx, physics_spec, feature_spec, values):
    """The FDFD line placement checks of every channel polarisation present (deduplicated) and an info with sigma_s
    and the vacuum normal-incidence transmission per channel."""
    channels, _ = _model_channels(physics_spec, vctx.parameters)
    channels = channels or ()
    issues = {}
    for polarization in dict.fromkeys(channel.polarization for channel in channels):
        for issue in conducting_sheet_line_issues(vctx, physics_spec, feature_spec, polarization):
            issues.setdefault((issue.level, issue.message), issue)
    issues = list(issues.values())
    path = feature_path(physics_spec, feature_spec)
    try:
        conductivity = sheet_conductivity_from_values(values)
    except (TypeError, KeyError):
        return issues   # reported by the param checks
    except ValueError as error:
        return issues + [Issue('error', path, str(error))]
    parts = []
    for channel in channels:
        sigma = conductivity(channel.omega)
        transmission = 1.0 / abs(1.0 + float(ETA0) * sigma / 2.0) ** 2
        parts.append(f'channel {channel.name}: sigma_s = {_complex_text(sigma)} S (vacuum normal-incidence '
                     f'transmission {transmission:.4g})')
    return issues + ([Issue('info', path, '; '.join(parts))] if parts else [])


# ---- feature params and types ----
HARMONIC_CHANNEL_PARAMS = (
    Param('definition', 'choice', 'wavelength', label='Defined by', choices=('wavelength', 'combination'),
          choice_labels=(('wavelength', 'Wavelength (input)'), ('combination', 'Combination of channels')),
          help='wavelength: an input channel (rank 0). combination: a generated channel at an integer combination of '
               'other channels (rank 1 + the highest rank it names), so mixing products land on it exactly.',
          tip='How the frequency of this channel is set: by its own wavelength (a pump or signal), or as a '
              'combination of other channels (a harmonic or mixing product).'),
    Param('wavelength', 'float', 1.55e-6, label='Wavelength', unit='m', min=0.0, min_exclusive=True,
          visible_if=(('definition', ('wavelength',)),), follows_parameters=True,
          help='Vacuum wavelength of an input channel; sweep it for spectra (e.g. SHG versus pump wavelength), with '
               'reuse_build on one build: then give the media whose values hold at the first input channel their '
               'reference_wavelength. Typical 0.8e-6 to 2e-6 m.',
          tip='Vacuum wavelength of this input channel, in metres: 1.55e-6 for 1550 nm.'),
    Param('combination', 'str', '2 p', label='Combination', visible_if=(('definition', ('combination',)),),
          help="Integer combination of other channel names, e.g. '2 p' (SHG of p), 'p + s' (SFG), 'p - s' (DFG), "
               "'2 p - s' (FWM idler); '*' optional. Parsed, not evaluated; frequency > 0, no cycles. A polarization "
               'both channel is named without _ez / _hz.',
          tip="Frequency of this channel as a combination of other channels, for example '2 p' for the second "
              "harmonic of channel p or 'p + s' for their sum frequency."),
    Param('polarization', 'choice', 'ez', label='Polarisation', choices=POLARIZATIONS,
          choice_labels=(('ez', 'Electric field out of plane'), ('hz', 'Magnetic field out of plane'),
                         ('both', 'Both (two channels)')),
          help='ez: E_z (an em_fdfd_ez solve); hz: E_x, E_y (em_fdfd_hz); both: two channels <name>_ez, <name>_hz '
               '(two factorisations: memory doubles). Chi2 tensors couple the polarisations (d31 E_z^2 -> P_x, GaAs '
               'd14 E_x E_y -> P_z), so a generated channel may need the other polarisation than its pump.',
          tip='Which field the channel solves: electric field out of the plane, magnetic field out of the plane '
              '(electric field in the plane), or both as two channels.'),
    *(Param(f'bloch_k{axis}', 'float', 0.0, label=f'Bloch wave vector {axis}', unit='rad/m',
            visible_if=(('definition', ('wavelength',)),),
            help=f'Input channels, only with periodic bc_{axis}_lo / _hi (validation warns otherwise): Bloch wave '
                 f'F({axis} + L) = F({axis}) exp(-j k{axis} L) per meshed period L, as em_fdfd_* bloch_k{axis} '
                 '(oblique incidence: k0 sin(theta)). A generated channel carries the combination of its inputs\' k '
                 '(2 p: 2 k_p); an input reached by frequency only must match k modulo 2 pi / L (validation error). '
                 'k != 0: no port line of that channel spanning the period (error); surface_chi2 and '
                 'sheet_nonlinearity take the phase, so k = (omega / c) n sin(theta) as a swept parameter is an angle '
                 'sweep.',
            tip=f'Phase step of this input wave from one period to the next along {axis}, in radians per metre, for '
                'periodic edges.\n\n0 means no phase step, as at normal incidence. Generated channels take the '
                'matching phase step themselves.')
      for axis in ('x', 'y')),
)
_HARMONIC_CHANNEL = FeatureType(
    _CHANNEL_FEATURE, 'Harmonic channel', 'domain_condition', None, params=HARMONIC_CHANNEL_PARAMS,
    description='One frequency (and polarisation); the feature name (an identifier) is the channel name. Every channel '
                'is its own em_fdfd_ez / _hz solve on the shared mesh, materials evaluated at its frequency (phase '
                'matching comes from the dispersion). Only chi2 / chi3 processes landing on a declared channel are '
                'computed (no automatic closure; validation info lists near misses). At least one input channel; '
                'sources and monitors name their channel. Mirror faces: inputs have that E parity, a generated channel '
                's^(sum of its coefficients) (2 p, p - s even; 3 p, p + s - i odd), so an even channel solves an '
                'antisymmetric face as symmetric (unfolded fields follow); an input reached by frequency only must '
                'have the parity of the process (validation error). The image half holds the mirrored crystal.',
    summary='Declares one wavelength the nonlinear model solves: an input such as a pump, or a product such as '
            'the second harmonic. Sources and monitors name the channel they belong to.')

_D_HELP_CLASSES = {name: tuple(crystal_class for crystal_class, names in CRYSTAL_CLASSES.items() if name in names)
                   for name in CRYSTAL_CLASSES['general']}
# one help for every d_il (no name or class list: visible_if shows the classes), so equal neighbours share one entry
_D_HELP = ('d = chi2 / 2 in crystal axes, Voigt il: i = polarisation component (1 x, 2 y, 3 z), l = field pair (1 xx, '
           '2 yy, 3 zz, 4 yz, 5 xz, 6 xy); 1 pm/V = 1e-12 m/V. SHG with one field component: P(2 omega) = eps0 d E^2.')


def _d_param(name):
    classes = _D_HELP_CLASSES[name]
    return Param(name, 'float', 0.0, label=name, unit='m/V', visible_if=(('crystal_class', classes),),
                 help=_D_HELP, tip=f'Nonlinear coefficient {name} in metres per volt: 1 pm/V is 1e-12.')


CHI2_MEDIUM_PARAMS = (
    Param('crystal_class', 'choice', '3m', label='Crystal class', choices=CLASS_CHOICES, choice_labels=CLASS_LABELS,
          help='Point group fixing the non-zero d_il (Kleinman symmetry, except general): 3m (LiNbO3, LiTaO3, BBO: '
               'd22, d31 = d15 = d24, d33, d16 = d21 = -d22; LN |d33| ~ 2.5e-11, |d31| ~ 4.6e-12, |d22| ~ 2.1e-12 m/V '
               'at 1.06 um), -43m (GaAs, GaP, InP, ZnS: d14 = d25 = d36; GaAs ~ 1.2e-10 m/V at 1.55 um), -42m (KDP, '
               'ZnGeP2, AgGaS2: d14 = d25, d36; two-fold axes along crystal x and y; Kleinman d14 = d36), -6m2 (GaSe: '
               'd22 = -d16 = -d21; mirror perpendicular to crystal x, as 3m), 6mm (AlN, GaN, ZnO: d15 = d24, d31 = '
               'd32, d33), mm2 (KTP: d15, d24, d31, d32, d33), 32 (quartz: d11, d12 = d26 = -d11, d14, d25 = -d14), '
               'general (all 18; power exchange exact only for Kleinman-symmetric values). Signs follow the crystal '
               f'axes of orientation. {CLASS_FROM_MATERIAL_HELP}',
          tip='Symmetry class of the crystal, which decides which nonlinear coefficients exist: 3m for lithium '
              'niobate, -43m for gallium arsenide, -42m for KDP and zinc germanium phosphide, -6m2 for gallium '
              'selenide, 6mm for aluminium or gallium nitride, mm2 for KTP, 32 for quartz.\n\nFrom the material takes '
              'the class and the coefficients of the library material in the selected region, measured at one '
              'wavelength.'),
    *(_d_param(name) for name in CRYSTAL_CLASSES['general']),
)
_ORIENTATION_PARAMS = (
    Param('orientation', 'choice', 'z_cut', label='Orientation', choices=('z_cut', 'x_cut', 'y_cut', 'euler'),
          choice_labels=(('z_cut', 'Crystal axis c along z (out of plane)'), ('x_cut', 'Crystal axis c along x'),
                         ('y_cut', 'Crystal axis c along y'), ('euler', 'Euler angles')),
          help='Crystal x, y, z along model: z_cut x, y, z (c out of plane, E_z channels see d33); x_cut y, z, x (c '
               'along x); y_cut z, x, y (c along y); euler: Rz(euler_alpha) Rx(euler_beta) Rz(euler_gamma) (column a = '
               'crystal axis a in model coordinates).',
          tip='How the crystal is cut relative to the drawing: the crystal c axis out of the plane, along x or along y, '
              'or general Euler angles.'),
    *(Param(f'euler_{angle}', 'float', 0.0, label=f'Euler {angle}', unit='deg', visible_if=(('orientation', ('euler',)),),
            help='z-x-z Euler angle of the rotation crystal -> model axes Rz(alpha) Rx(beta) Rz(gamma).',
            tip='Euler angle of the crystal orientation, in degrees.')
      for angle in ('alpha', 'beta', 'gamma')),
)
CHI2_MEDIUM_PARAMS = CHI2_MEDIUM_PARAMS + _ORIENTATION_PARAMS + (
    Param('poling', 'float', 1.0, label='Poling', unit='1', field_dependent=True,
          help='Domain sign per cell: >= 0 keeps the tensor, < 0 inverts it. Periodic poling (QPM): sign(sin(2 * pi * '
               'x / Lambda)), Lambda = 2 pi / |k(2 omega) - 2 k(omega)| = lambda / (2 |n(2 omega) - n(omega)|) of the '
               'guided modes; chirped gratings likewise. 1 = unpoled.',
          tip='Sign of the crystal domain at each point: 1 keeps the crystal as is, -1 flips it. A formula such as '
              'sign(sin(2*pi*x/period)) gives periodic poling, which keeps the harmonic in step with the pump '
              '(quasi phase matching).'),
)


def _miller_param(reference):
    return Param('miller_scaling', 'bool', False, label="Miller's rule",
                 help="Miller's rule on every process: chi(n)(w; w1..wn) ~ chi1(w) chi1(w1)..chi1(wn), chi1 = Re eps_r "
                      '- 1 averaged over the medium at each channel frequency (once at build; run log lists the '
                      f'factors), normalised so the given coefficients hold for {reference}. Off: one '
                      'frequency-independent tensor. Validation uses unscaled values; scaled tensors are not fully '
                      'permutation symmetric (power_exchange_imbalance no longer ~0).',
                 tip='Lets the nonlinear coefficient follow the material dispersion (Miller\'s rule); off uses one '
                     'value at every wavelength.')


CHI2_MEDIUM_PARAMS = CHI2_MEDIUM_PARAMS + (
    _miller_param('SHG of reference_wavelength, d(2 w_r; w_r, w_r)'),
    Param('reference_wavelength', 'float', None, label='Reference wavelength', unit='m', min=0.0, min_exclusive=True,
          optional=True, visible_if=(('miller_scaling', (True,)),),
          help="Pump wavelength of the SHG process the d coefficients are given for (Miller's rule reference); empty "
               '= the first input channel. crystal_class material: that of the library data.',
          tip='Pump wavelength at which the nonlinear coefficients are given; empty means the first input channel.'),
) + DESIGN_RESPONSE_PARAMS
_CHI2_MEDIUM = with_design_response(FeatureType(
    _CHI2_FEATURE, 'Second-order nonlinear medium', 'domain_condition', 'domain', params=CHI2_MEDIUM_PARAMS,
    description='Bulk chi2 of the selected domains: the crystal-class tensor rotated into model axes, times the '
                'poling sign per cell. Response (exp(+j omega t) phasors): P(w3) = eps0 2^(1-n) sum over ordered '
                'source tuples chi2 : E E, so SHG P(2w) = eps0 d E^2, SFG P(w1 + w2) = 2 eps0 d E1 E2, DFG P(w1 - w2) '
                '= eps0 chi2 E1 conj(E2). Products at the cell centres (hz E_x / E_y by face means, P returned by the '
                'area-weighted adjoint: discrete power exchange exact). Overlapping media add. 2D: fields and powers '
                'per unit z length, so P_2w / P_w^2 is in m/W (multiply by an effective height for a 3D guide).',
    summary='Gives the selected region a second-order optical nonlinearity (second harmonic, sum and difference '
            'frequencies), with crystal class, cut and optional periodic poling.',
    apply=_apply_chi2_medium, validate=_validate_chi2_medium, memory_estimate=_chi2_memory_estimate))

_N2_BETA = (('strength', ('n2_beta',)),)
_MILLER = (('miller_scaling', (True,)),)
_FREE_CARRIERS = (('free_carriers', (True,)),)
CHI3_MEDIUM_PARAMS = (
    Param('tensor', 'choice', 'isotropic', label='Tensor', choices=TENSOR_CHOICES, choice_labels=TENSOR_LABELS,
          help='isotropic: chi_xxyy = chi_xyxy = chi_xyyx = chi_xxxx / 3 (glasses, amorphous films); cubic: chi_iijj '
               '= chi_ijij = chi_ijji = anisotropy chi_xxxx / 3 in crystal axes (m3m: Si, Ge, GaAs), rotated by '
               f'orientation; {TENSOR_GENERAL_HELP}',
          tip='Symmetry of the third-order response: isotropic for glasses, cubic for crystals such as silicon, or a '
              'table of the components of any crystal.'),
    Param('anisotropy', 'float', 1.0, label='Anisotropy', unit='1', min=0.0, visible_if=(('tensor', ('cubic',)),),
          help='rho = 3 chi_xxyy / chi_xxxx of the cubic tensor (1 = isotropic; silicon ~1.27 at 1.55 um).',
          tip='Cubic anisotropy of the third-order response: 1 is isotropic, silicon about 1.27.'),
    CHI3_RATIOS,
    *(replace(param, visible_if=ORIENTED) if param.name == 'orientation' else param
      for param in _ORIENTATION_PARAMS),
    Param('strength', 'choice', 'n2_beta', label='Strength given by', choices=('n2_beta', 'chi3', MATERIAL_CHOICE),
          choice_labels=STRENGTH_LABELS,
          help='n2_beta: chi_xxxx = (4 eps0 c n0^2 / 3) (n2 - j c tpa_beta / (2 omega_ref)) (as em_fdtd_* '
               'nonlinear_medium); chi3: chi_xxxx = chi3_real + j chi3_imag. One chi3 serves every process (real '
               f'materials differ: thg_scale, fwm_scale, miller_scaling). {STRENGTH_FROM_MATERIAL_HELP}',
          tip='Whether the strength is given as the Kerr index and two-photon absorption, as the susceptibility chi3 '
              'itself, or taken from the library material in the selected region (measured at one wavelength).'),
    Param('n2', 'float', 0.0, label='Kerr index n2', unit='m^2/W', visible_if=_N2_BETA,
          help='dn = n2 I, I = n0 c eps0 |E|^2 / 2 (linearly polarised plane wave). Silicon ~4.5e-18 to 6e-18, Si3N4 '
               '~2.5e-19, silica ~2.6e-20 m^2/W at 1.55 um.',
          tip='Intensity-dependent refractive index: silicon about 5e-18, silicon nitride about 2.5e-19 square '
              'metres per watt.'),
    Param('tpa_beta', 'float', 0.0, label='Two-photon absorption', unit='m/W', min=0.0, visible_if=_N2_BETA,
          help='dI/dz = -beta I^2 (Im chi3 < 0); silicon ~8e-12 m/W at 1.55 um. Its power: scalar '
               'nonlinear_absorption (pump_depleted).',
          tip='Two-photon absorption coefficient: silicon at 1550 nm about 8e-12 metres per watt.'),
    Param('background_index', 'float', None, label='Background index', unit='1', min=0.0, min_exclusive=True,
          optional=True, visible_if=_N2_BETA + _FREE_CARRIERS + RAMAN_NEEDS_INDEX,
          help='n0 of the n2 / beta conversion and the free-carrier permittivity; empty = Re sqrt(eps_r(omega_ref)) '
               'per cell (poles included, once at build). Required for strength chi3 with raman crystal (conversion of '
               'raman_gain).',
          tip='Refractive index used to convert the Kerr index into chi3; leave empty to use the material index of '
              'each cell.'),
    Param('reference_wavelength', 'float', None, label='Reference wavelength', unit='m', min=0.0,
          min_exclusive=True, optional=True, visible_if=_N2_BETA + _MILLER + _FREE_CARRIERS,
          help="Wavelength of n2 / tpa_beta (omega_ref of the TPA term and n0), the Miller's-rule reference (SPM) and "
               'the free-carrier coefficients; empty = the first input channel.',
          tip='Wavelength at which the Kerr index and two-photon absorption are given; empty means the first '
              'input channel.'),
    Param('chi3_real', 'float', 0.0, label='chi3 real part', unit='m^2/V^2', visible_if=(('strength', ('chi3',)),),
          help='Re chi_xxxx (silicon ~2.5e-19 at 1.55 um).',
          tip='Real part of the third-order susceptibility, in square metres per square volt.'),
    Param('chi3_imag', 'float', 0.0, label='chi3 imaginary part', unit='m^2/V^2', max=0.0,
          visible_if=(('strength', ('chi3',)),),
          help='Im chi_xxxx (< 0 = loss).',
          tip='Imaginary part of the third-order susceptibility: zero or negative (absorption).'),
    Param('thg_scale', 'float', 1.0, label='Third-harmonic factor', unit='1',
          help='Factor on chi3 for THG (3 w) and TFG (w1 + w2 + w3) of this medium and their back-action onto the '
               'pump (3 w - w - w -> w), so the power exchange stays balanced (real THG chi3 differs from the Kerr '
               'one); 1 = Kerr chi3, 0 drops them.',
          tip='Multiplies the third-order susceptibility for third-harmonic generation only; 1 uses the Kerr value.'),
    Param('fwm_scale', 'float', 1.0, label='Four-wave mixing factor', unit='1',
          help='Factor on chi3 for FWM (w1 + w2 - w3 onto a channel, not SPM / XPM) of this medium; 1 = Kerr chi3, '
               '0 drops them.',
          tip='Multiplies the third-order susceptibility for four-wave mixing only; 1 uses the Kerr value.'),
    _miller_param('SPM at reference_wavelength (the n2 / tpa_beta process)'),
    *RAMAN_PARAMS,
    Param('free_carriers', 'bool', False, label='Free carriers',
          help='Steady-state carriers from TPA (pump_depleted only; undepleted ignores them with a warning): N = '
               'carrier_lifetime G per cell, G = TPA power density of the SPM / XPM terms / (2 hbar omega) (no '
               'diffusion: N follows the local I^2); every channel sees dn = -fcd_coefficient N and alpha = '
               'fca_cross_section N, both x (lambda / reference_wavelength)^2, as delta eps = 2 n0 dn - j n0 c alpha / '
               'omega. Linear in N. Diffusion, contacts and junction sweep-out instead of a fixed lifetime: off here, '
               'with drift_diffusion and the couplings em_semiconductor_two_photon_generation and '
               'semiconductor_em_free_carriers. Field carrier_density, scalars free_carrier_absorption, '
               'peak_carrier_density.',
          tip='Adds the absorption and index change of free carriers created by two-photon absorption (silicon); '
              'only in the self-consistent (pump depleted) mode.'),
    Param('carrier_lifetime', 'float', 1e-9, label='Carrier lifetime', unit='s', min=0.0, visible_if=_FREE_CARRIERS,
          help='Effective lifetime: silicon wires ~0.5-3 ns, ~10-100 ps with sweep-out by a reverse-biased junction; '
               '0 = no carriers.',
          tip='How long the free carriers live: about 1 ns in a silicon waveguide, much less with carrier sweep-out.'),
    Param('fcd_coefficient', 'float', 1.35e-27, label='Carrier index coefficient', unit='m^3', min=0.0,
          visible_if=_FREE_CARRIERS,
          help='dn = -fcd_coefficient N at reference_wavelength; silicon at 1.55 um ~1.35e-27 (equal electron and hole '
               'densities, linear Soref-Bennett fit).',
          tip='Index decrease per free carrier, in cubic metres: about 1.35e-27 for silicon at 1550 nm.'),
    Param('fca_cross_section', 'float', 1.45e-21, label='Carrier absorption cross-section', unit='m^2', min=0.0,
          visible_if=_FREE_CARRIERS,
          help='alpha = fca_cross_section N at reference_wavelength; silicon at 1.55 um ~1.45e-21 (equal electron and '
               'hole densities).',
          tip='Absorption per free carrier, in square metres: about 1.45e-21 for silicon at 1550 nm.'),
    *DESIGN_RESPONSE_PARAMS,
)
_CHI3_MEDIUM = with_design_response(FeatureType(
    _CHI3_FEATURE, 'Third-order nonlinear medium', 'domain_condition', 'domain', params=CHI3_MEDIUM_PARAMS,
    description='Bulk chi3 of the selected domains (tensor rotated into model axes, n2 / beta scaled by n0^2 per '
                'cell). Response (exp(+j omega t) phasors): THG P(3w) = (1/4) eps0 chi3 E^3, SPM P(w) = (3/4) eps0 '
                'chi3 |E|^2 E, XPM P(w1) = (6/4) eps0 chi3 |E2|^2 E1, degenerate FWM P(2 wp - ws) = (3/4) eps0 chi3 '
                'Ep^2 conj(Es). raman: delayed response of the lattice (stimulated Raman gain and loss, CARS). '
                'Undepleted keeps only THG / FWM-type terms feeding higher-rank channels; SPM / XPM '
                '(a channel on itself) need pump_depleted. Products at the cell centres as chi2_medium; overlapping '
                'media add; 2D (per unit z length).',
    summary='Gives the selected region a third-order optical nonlinearity: Kerr effect, two-photon absorption, third '
            'harmonic and four-wave mixing.',
    apply=_apply_chi3_medium, validate=_validate_chi3_medium, memory_estimate=_chi3_memory_estimate))
_PEC_DOMAIN = FeatureType(
    'pec_domain', 'Perfect electric conductor', 'domain_condition', 'domain',
    description='In every channel. E_z channels: '
                f"{_fdfd_feature('ez', 'pec_domain').description} H_z channels: "
                f"{_fdfd_feature('hz', 'pec_domain').description}",
    summary=_fdfd_feature('ez', 'pec_domain').summary, apply=_apply_pec,
    memory_estimate=lambda values, n_selected_cells, mesh: MemoryEstimate.from_items(
        build_extra=BOOL_BYTES * int(mesh.n_cells)))   # per-channel masks: the physics estimator
_EZ_SHEET = _fdfd_feature('ez', _SHEET_FEATURE)
_CONDUCTING_SHEET = FeatureType(
    _SHEET_FEATURE, _EZ_SHEET.label, _EZ_SHEET.category, _EZ_SHEET.selection_kind, params=_EZ_SHEET.params,
    object_kinds=_EZ_SHEET.object_kinds, max_entities=_EZ_SHEET.max_entities,
    description=('In every channel, sigma_s at each channel frequency (linear; sheet_nonlinearity on the same line '
                 f'adds the nonlinear response). {_EZ_SHEET.description}'),
    summary=_EZ_SHEET.summary, apply=_apply_conducting_sheet, validate=_validate_conducting_sheet,
    memory_estimate=_EZ_SHEET.memory_estimate)   # run items of one assembly at a time (channels assemble in turn)
_FDFD_DESIGN_REGION = design_region_feature()
_DESIGN_REGION = with_sheet_checks(replace(   # the em_fdfd_* feature on NonlinearHarmonicPhysics.add_design_region
    _FDFD_DESIGN_REGION,                      # (same signature)
    description=f'{_FDFD_DESIGN_REGION.description} Here one region writes eps_r, eps_xx, eps_yy (every channel at '
                'its own frequency), and the strength of the chi2 / chi3 media on its cells whose design_response is '
                'solid or void follows the density (the others stay at full strength); poling is designed by '
                'poling_design; nonlinear sheets stay as drawn (warning). Optimization: undepleted (cascade '
                'adjoint) or pump_depleted (fixed-point adjoint; iteration_method newton with a chi3 medium).'))


# ---- settings and material vocabulary ----
# Bloch k is per channel (harmonic_channel bloch_kx / bloch_ky of the inputs, the combination of generated channels:
# solver.channel_boundary_config), so the physics-level FDFD bloch_kx / bloch_ky settings are not offered; nor the
# triangles-only discretization (em_fdfd_nonlinear runs on tensor meshes).
_OMITTED_SETTINGS = frozenset({'wavelength', 'bloch_kx', 'bloch_ky', 'discretization', 'periodic_shift'})
_PUMP_DEPLETED = (('coupling_mode', ('pump_depleted',)),)
_NONLINEAR_SETTINGS = (
    Param('coupling_mode', 'choice', 'undepleted', label='Coupling mode', choices=COUPLING_MODES,
          choice_labels=(('undepleted', 'Undepleted (one pass)'), ('pump_depleted', 'Pump depleted (self-consistent)')),
          help='undepleted: each channel solved once in rank order (inputs 0, a combination 1 + the highest rank it '
               'names), fed only by lower-rank channels (no back-action, SPM / XPM or free carriers; small '
               'conversion: a warning when more than a few percent of a driven channel would be converted, scalar '
               'depletion_left_out). pump_depleted: every mixing term and the chi3 free carriers, self-consistent by '
               'iteration_method to tolerance.',
          tip='Undepleted solves each wavelength once and ignores the reaction on the pump; pump depleted iterates '
              'until all wavelengths agree (strong conversion, Kerr effect, parametric gain).'),
    Param('iteration_method', 'choice', 'picard', label='Iteration method', choices=ITERATION_METHODS,
          choice_labels=(('picard', 'Sweeps with Anderson acceleration'), ('newton', "Newton's method")),
          visible_if=_PUMP_DEPLETED,
          help='picard: block Gauss-Seidel sweeps in rank order with relaxation and Anderson acceleration, the SPM / '
               'XPM / carrier diagonal lagged in the channel operator (reassembled, GMRES on the recycled factor each '
               'sweep); cheap, converges while conversion per pass is moderate. newton: Newton-Krylov with the exact '
               f'Wirtinger Jacobian, GMRES (restart {GMRES_RESTART}, <= {GMRES_MAX_ITERATIONS} products per step) '
               "preconditioned by the channels' factors, Eisenstat-Walker forcing, backtracking; one back-substitution "
               'per nonlinear channel per product; quadratic near the solution (high conversion, parametric gain near '
               'threshold, cavities, strong Kerr). Kerr and carriers stay in the rhs (q_abs then holds only linear '
               'losses). cusolver_qr refactorises every solve, which newton multiplies.',
          tip='How the self-consistent solve iterates: sweeps with acceleration, or Newton steps (fewer but more '
              'expensive iterations; more robust at strong conversion).'),
    Param('tolerance', 'float', 1e-8, label='Iteration tolerance', unit='1', min=0.0, min_exclusive=True,
          visible_if=_PUMP_DEPLETED,
          help='Stop at max_k ||G_k - x_k|| / ||G_k|| <= tolerance, G = channel fields solved from the stored fields x '
               '(picard: one sweep; newton: one solve per channel from the iterate): the fixed-point update, not the '
               'operator residual. Picard GMRES reaches 1e-10: stay above ~1e-9.',
          tip='How little the fields may still change between iterations when the self-consistent solve stops.'),
    Param('max_iterations', 'int', 50, label='Iteration limit', min=1, visible_if=_PUMP_DEPLETED,
          help='Sweeps (picard) or Newton steps per continuation step; newton also stops when its steps no longer '
               'lower the residual. Not converged: warning with the reason, last iterate kept (snapshot labels say so, '
               'summary nonlinear_solve converged false).',
          tip='Largest number of iterations of the self-consistent solve (per continuation step).'),
    Param('relaxation', 'float', 1.0, label='Relaxation', unit='1', min=0.0, max=1.0, min_exclusive=True,
          visible_if=_PUMP_DEPLETED,
          help='picard only: x + beta f (1 = plain sweeps); 0.3-0.7 for an oscillating iteration (high conversion, '
               'cavities).',
          tip='Damping of the sweeps: 1 is undamped; smaller values help when the iteration oscillates.'),
    Param('anderson_depth', 'int', 5, label='Anderson depth', min=0, visible_if=_PUMP_DEPLETED,
          help='picard only: history m (0 = relaxed Picard); 2 m stacked copies of every channel field on the GPU.',
          tip='How many previous sweeps the accelerated iteration remembers; 0 switches the acceleration off.'),
    Param('continuation_steps', 'int', 1, label='Continuation steps', min=1, visible_if=_PUMP_DEPLETED,
          help='Ramp every source amplitude through k / steps, each step warm-started from the previous (1 = none). '
               'Helps near bistability; on a Kerr S-curve the branch reached depends on the ramp.',
          tip='Number of steps in which the sources are ramped up to full strength; 1 means no ramp.'),
)
_SETTINGS = tuple(param for param in EM_FDFD_EZ.settings if param.name not in _OMITTED_SETTINGS) + _NONLINEAR_SETTINGS
_COMPLEX_EPS = ('Each channel uses the complex value at its own frequency: this - j sigma_e / (omega eps0) + every '
                'Drude / Lorentz pole chi(omega), so the dispersion sets the phase mismatch (non-dispersive materials '
                'are phase matched by construction).')
_MATERIAL_PROPERTIES = em_material_params('modes', {
    'eps_r': ('Isotropic: eps_zz (E_z channels) and eps_xx, eps_yy (H_z channels) unless the material sets a '
              f'component. {_COMPLEX_EPS} For a dispersive material the background eps_inf.'),
    'eps_zz': 'The component E_z channels see; overrides eps_r for E_z. z-cut LN: eps_r = n_o^2, eps_zz = n_e^2.',
    'sigma_e': 'On every E component; enters each channel at its own omega (see eps_r).',
    'mu_r': 'Real, 1 for optical materials; mu_r - j sigma_m / (omega mu0) per channel.',
    'sigma_m': 'mu_r gains -j sigma_m / (omega mu0) (artificial absorbers only).',
}, tips={'eps_zz': ('Permittivity for the electric field along z, out of the plane, seen by the channels with the '
                    "electric field out of the plane. When set it replaces 'Relative permittivity' for that "
                    'direction.')})
_STATE_FIELD_NAMES = ('ez_re', 'ez_im', 'hz_re', 'hz_im', 'q_abs', 'eps_r', 'eps_xx', 'eps_yy', 'sigma_e')
_Q_ABS_INFO = replace(NONLINEAR_FIELD_INFOS['absorbed_power'], name='q_abs')


# ---- physics validation ----
_shared_validate = make_validate_physics(_SLOT_ARRAYS, time_domain=False, solved_wavelengths=_channel_wavelengths)


def _has_dispersive_material(vctx):
    """True when a selected material (library merged) carries Drude / Lorentz poles or an nk_fit."""
    return any(poles for _, _, poles in selected_material_data(vctx.spec))


def _source_channels(physics_spec):
    """Channel names named by the enabled source features."""
    sources = set()
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _CHANNEL_FEATURE_NAMES and isinstance(feature.params, dict):
            if _fdfd_feature('ez', feature.type).category == 'source':
                sources.add(feature.params.get('channel'))
    return sources


def _selection_regions(vctx, selection):
    """(object names, bounding boxes (x0, y0, x1, y1), selects 'all') of a domain selection; failed objects skipped."""
    try:
        entities = expand_entities(vctx.spec, selection)
    except (ValueError, KeyError, TypeError):
        return set(), [], False
    names = {name for name in entities if name in vctx.shapes}
    boxes = []
    for name in names:
        try:
            boxes.append(bounding_box(name, vctx.shapes))
        except (KeyError, ValueError):
            continue
    return names, boxes, 'all' in entities


def _overlap_reason(vctx, first_region, second_region):
    """Why two (names, boxes, selects all) selection regions may share cells, None when they cannot."""
    first_names, _, first_all = first_region
    second_names, _, second_all = second_region
    shared = first_names & second_names
    if shared:
        return f"both select {', '.join(sorted(shared))}"
    if first_all or second_all:
        return "one selects 'all'"
    met = contact_of(vctx, first_names, second_names)
    return None if met is None or met.kind == 'touch' else met.text


def _media_overlap_issues(vctx, physics_spec, path):
    """Warning per pair of enabled media of one order that share cells (an object, 'all', overlapping shapes)."""
    issues = []
    for feature_type, order in _MEDIUM_ORDERS.items():
        regions = [(feature, _selection_regions(vctx, feature.selection))
                   for feature in _enabled_features(physics_spec, feature_type)]
        for index, (first, first_region) in enumerate(regions):
            for second, second_region in regions[index + 1:]:
                reason = _overlap_reason(vctx, first_region, second_region)
                if reason is not None:
                    issues.append(Issue('warning', path, f"chi{order} media '{first.name}' and '{second.name}' may "
                                                         f'overlap ({reason}): their tensors add in shared cells, '
                                                         'which is usually unintended (one medium per material; '
                                                         'poling flips domains inside one medium)'))
    return issues


def _port_kerr_issues(vctx, physics_spec, path):
    """pump_depleted with Kerr terms: warning per mode source / monitor whose line may cross a chi3 medium (its slab
    mode is solved without the Kerr permittivity)."""
    media = [(feature, _selection_regions(vctx, feature.selection))
             for feature in _enabled_features(physics_spec, _CHI3_FEATURE)]
    issues = []
    for feature in physics_spec.features:
        if not feature.enabled or feature.type not in _PORT_FEATURES:
            continue
        port_region = _selection_regions(vctx, feature.selection)
        for medium, region in media:
            if _overlap_reason(vctx, port_region, region) is not None:
                issues.append(Issue('warning', feature_path(physics_spec, feature),
                                    f"the line of {feature.type} '{feature.name}' may cross chi3 medium "
                                    f"'{medium.name}': its slab mode is solved without the Kerr permittivity, so at "
                                    'high power it no longer matches the guided mode there; place ports outside the '
                                    'Kerr region'))
                break
    return issues


def _medium_length(vctx, feature):
    """Largest extent [m] of a medium's selection (union bounding box; 'all': the domain), None when unknown."""
    _, boxes, selects_all = _selection_regions(vctx, feature.selection)
    if selects_all:
        return max(vctx.domain_size) if vctx.domain_size else None
    if not boxes:
        return None
    x0, y0 = min(box[0] for box in boxes), min(box[1] for box in boxes)
    x1, y1 = max(box[2] for box in boxes), max(box[3] for box in boxes)
    return max(x1 - x0, y1 - y0)


def _source_amplitude(vctx, feature, channel):
    """Peak |E| estimate [V/m] of a source feature on its channel: amplitude, or sqrt(4 eta0 P / lambda) of a mode
    power (an upper bound); None for point sources or unresolved values."""
    params = feature.params if isinstance(feature.params, dict) else {}
    values = vctx.values(EM_FDFD_NONLINEAR.feature_type(feature.type).params, params)
    name = _AMPLITUDE_PARAMS.get(feature.type) or _POWER_PARAMS.get(feature.type)
    if values is None or name is None:
        return None
    try:
        value = abs(float(values[name]))
    except (TypeError, ValueError, KeyError):   # a field-dependent expression: not estimated
        return None
    if feature.type in _POWER_PARAMS:
        wavelength = 2.0 * math.pi * C0 / channel.omega
        return math.sqrt(4.0 * float(ETA0) * value / wavelength)
    return value


def _undepleted_validity_issues(vctx, physics_spec, channels, applied, path):
    """Warning when a term's generated field estimate omega |P_NL / eps0| L / (2 c) (n = 1, source peak fields,
    cascaded in rank order) exceeds _UNDEPLETED_WARN_RATIO of its weakest source field."""
    index_by_name = {channel.name: index for index, channel in enumerate(channels)}
    amplitudes = {}
    for feature in physics_spec.features:
        params = feature.params if isinstance(feature.params, dict) else {}
        index = index_by_name.get(params.get('channel'))
        if not feature.enabled or feature.type not in _CHANNEL_FEATURE_NAMES or index is None \
                or channels[index].rank != 0:
            continue
        amplitude = _source_amplitude(vctx, feature, channels[index])
        if amplitude is not None:
            amplitudes[index] = max(amplitudes.get(index, 0.0), amplitude)
    lengths = {feature.name: _medium_length(vctx, feature) for feature in _medium_features(physics_spec)}
    worst = None   # (ratio, term, length)
    for term in sorted(applied, key=lambda term: channels[term.target].rank):
        source_amplitudes = [amplitudes.get(index) for index, _ in term.sources]
        length = lengths.get(term.medium)
        if length is None or any(amplitude is None or amplitude <= 0.0 for amplitude in source_amplitudes):
            continue
        strength = term.factor * max(abs(value) for _, _, value in term.components) * math.prod(source_amplitudes)
        generated = channels[term.target].omega * strength * length / (2.0 * C0)
        amplitudes[term.target] = amplitudes.get(term.target, 0.0) + generated
        ratio = generated / min(source_amplitudes)
        if worst is None or ratio > worst[0]:
            worst = (ratio, term, length)
    if worst is None or worst[0] <= _UNDEPLETED_WARN_RATIO:
        return []
    ratio, term, length = worst
    return [Issue('warning', path, f'undepleted validity: {term.process} {source_text(channels, term.sources)} -> '
                                   f'{channels[term.target].name} may generate ~{ratio:.2g} x its weakest source '
                                   f'field over the {length * 1e6:.3g} um of medium {term.medium} (estimate omega '
                                   '|P_NL| L / (2 eps0 c |E|) with n = 1 and peak source fields from amplitude or '
                                   f'mode power: an overestimate; chi3 n2 media without background_index at n0 = 1: '
                                   f'an underestimate); above {_UNDEPLETED_WARN_RATIO} the neglected pump depletion '
                                   "matters: use coupling_mode 'pump_depleted', or lower the source amplitudes or the "
                                   'medium length')]


def _mixing_issues(vctx, physics_spec, settings_values, path):
    """Channel rules, the mixing table (error when nothing couples or nothing acts in the coupling mode; info listing
    the processes, neglected back-action / Kerr terms, near misses, off-set products), unused channels, the
    phase-matching info, the undepleted validity guard and the pump-depleted port / back-end warnings."""
    if not _enabled_features(physics_spec, _CHANNEL_FEATURE):
        return [Issue('error', path, f'{TYPE_NAME} needs harmonic_channel features: at least one input channel '
                                     "(a wavelength) and the generated ones (e.g. '2 p')")]
    channels, problem = _model_channels(physics_spec, vctx.parameters)
    if channels is None:
        return [Issue('error', path, f'harmonic channels: {problem}')]
    media = _media_tensors(vctx.values, physics_spec, channels, vctx.spec)
    if not media:
        return [Issue('error', path, f'no enabled {_CHI2_FEATURE}, {_CHI3_FEATURE}, surface_chi2 or '
                                     'sheet_nonlinearity: nothing couples the channels')]
    table = build_mixing_table(channels, media)
    if not table.terms:
        reason = '; '.join(table.dropped[:_LOW_ORDER_INFO_TERMS]) or 'no exact frequency combination of the channels'
        return [Issue('error', path, f'no process couples the channels ({reason})')]
    pump_depleted = settings_values['coupling_mode'] == 'pump_depleted'
    applied = table.terms if pump_depleted else table.undepleted_terms()
    if not applied:
        return [Issue('error', path, 'undepleted: no process feeds a channel from channels of lower rank (only '
                                     'back-action or Kerr terms, e.g. SPM of a single channel); declare generated '
                                     "channels as combinations of the inputs, or use coupling_mode 'pump_depleted'")]
    issues = [Issue('info', path, f"mixing ({settings_values['coupling_mode']}): "
                                  + '; '.join(describe_mixing(table, applied)))]
    neglected = len(table.terms) - len(applied)
    if neglected:
        issues.append(Issue('info', path, f'{neglected} back-action / Kerr term(s) on channels of equal or lower rank '
                                          "are neglected in the undepleted mode (coupling_mode 'pump_depleted' "
                                          'includes them)'))
    if pump_depleted:
        issues.extend(_pump_depleted_issues(vctx, physics_spec, settings_values, table, path))
    for text in table.near_misses[:_LOW_ORDER_INFO_TERMS]:
        issues.append(Issue('info', path, text))
    if table.off_set_count:
        issues.append(Issue('info', path, f'{table.off_set_count} product(s) of the media fall on no channel and are '
                                          f"not computed, e.g. {'; '.join(table.off_set[:_LOW_ORDER_INFO_TERMS])}"))
    targets = {term.target for term in applied}
    sources = _source_channels(physics_spec)
    for index, channel in enumerate(channels):
        if channel.rank == 0 and channel.name not in sources:
            issues.append(Issue('warning', path, f'input channel {channel.name} has no source feature: its field is '
                                                 'zero, so nothing it drives is generated'))
        elif channel.rank > 0 and index not in targets:
            issues.append(Issue('warning', path, f'channel {channel.name} receives no applied process: it holds only '
                                                 'the field of its own sources'))
    if len({channel.omega for channel in channels}) > 1 and not _has_dispersive_material(vctx):
        issues.append(Issue('info', path, 'no material has dispersion poles: bulk material dispersion is absent, but '
                                          'waveguide dispersion and birefringence (different permittivity arrays '
                                          'per polarisation) still set the phase mismatch'))
    if any(_raw_flag(feature, 'miller_scaling') for feature in _medium_features(physics_spec)):
        issues.append(Issue('info', path, "Miller's rule media: the factors above are unscaled; the build scales them "
                                          'by the channel chi1 (run log)'))
    carrier_media = [feature.name for feature in _enabled_features(physics_spec, _CHI3_FEATURE)
                     if _raw_flag(feature, 'free_carriers')]
    if carrier_media and not pump_depleted:
        issues.append(Issue('warning', path, f"free carriers of {', '.join(carrier_media)} act only with "
                                             "coupling_mode 'pump_depleted' (they need the SPM / XPM absorption of "
                                             'the channels): ignored in the undepleted mode'))
    if pump_depleted:
        return issues
    return issues + _undepleted_validity_issues(vctx, physics_spec, channels, applied, path)


def _channel_phase_issues(vctx, physics_spec, settings_values, path):
    """Per-channel Bloch k and mirror parity: an input k on a non-periodic axis (warning, ignored); a process landing by
    frequency only with a mismatched k or parity (error, mixing.inexact_term_issues); with k != 0 on a channel its
    port lines spanning that Bloch period (error)."""
    channels, _ = _model_channels(physics_spec, vctx.parameters)
    if not channels:
        return []   # reported by _mixing_issues
    periodic = {axis: settings_values[f'bc_{axis}_lo'] == 'periodic' for axis in 'xy'}
    issues = []
    features = {feature.name: feature for feature in _enabled_features(physics_spec, _CHANNEL_FEATURE)}
    for channel in channels:
        feature = features.get(channel.frequency_name)
        for axis, wavenumber in zip('xy', channel.bloch_k):
            if channel.rank == 0 and wavenumber != 0.0 and not periodic[axis] and feature is not None:
                issues.append(Issue('warning', feature_path(physics_spec, feature),
                                    f'bloch_k{axis} = {wavenumber:.4g} rad/m is ignored: bc_{axis}_lo / bc_{axis}_hi '
                                    'are not periodic'))
    bloch_axes = {channel.name: tuple(axis for axis, wavenumber in zip('xy', channel.bloch_k)
                                      if periodic[axis] and wavenumber != 0.0) for channel in channels}
    if any(bloch_axes.values()):
        for feature in physics_spec.features:
            if feature.enabled and is_fdfd_port_feature(feature) and isinstance(feature.params, dict):
                axes = bloch_axes.get(feature.params.get('channel'), ())
                if axes:
                    issues.extend(bloch_period_line_issues(vctx, physics_spec, feature, axes))
    media = _media_tensors(vctx.values, physics_spec, channels, vctx.spec)
    if not media:
        return issues
    if vctx.mesh is not None:   # periodic axes carry no padding: the grid length is the period
        lengths = tuple(float(edges[-1] - edges[0]) for edges in (vctx.mesh.x_edges, vctx.mesh.y_edges))
    else:
        lengths = tuple(vctx.domain_size) if vctx.domain_size else (None, None)
    periods = tuple(length if periodic[axis] else None for axis, length in zip('xy', lengths))
    odd_mirror = any(MIRROR_SIGNS.get(settings_values[f'bc_{face}']) == -1 for face in FACES)
    for text in inexact_term_issues(build_mixing_table(channels, media), periods, odd_mirror):
        issues.append(Issue('error', path, text))
    return issues


def _pump_depleted_issues(vctx, physics_spec, settings_values, table, path):
    """Info on the Kerr operator terms; warnings for a GPU QR back end (one factorisation per channel and sweep) and
    for mode ports crossing a chi3 medium."""
    issues = []
    newton = settings_values['iteration_method'] == 'newton'
    kerr = [term for term in table.terms if term.kerr]
    if kerr:
        if newton:
            text = ('stay in the rhs; the Newton Jacobian holds them exactly, so every solve reuses the channel '
                    'factor')
        else:
            text = ('their diagonal enters the channel operator from the previous sweep (lagged; the channel factor '
                    'is reused by GMRES), so a strong Kerr phase may need relaxation < 1, continuation_steps > 1 or '
                    "iteration_method 'newton'")
        issues.append(Issue('info', path, f'{len(kerr)} SPM / XPM term(s): {text}'))
        issues.extend(_port_kerr_issues(vctx, physics_spec, path))
    back_end = resolved_back_end(vctx.solvers(physics_spec))
    if back_end == 'cusolver_qr':
        per = 'Newton GMRES product' if newton else 'sweep'
        issues.append(Issue('warning', path, "pump_depleted with the GPU QR back end (cusolver_qr) refactorises every "
                                             f'channel in every {per} (no factor is kept): install scipy for '
                                             "'scipy_splu', whose factors are reused by every solve"))
    # a device factor without GMRES recycling (MUMPS / PARDISO host factors are recycled like SuperLU)
    elif back_end not in (None, 'scipy_splu') + HOST_DIRECT_BACK_ENDS and kerr and not newton:
        issues.append(Issue('info', path, f"back end '{back_end}' keeps no factor GMRES can recycle: with picard every "
                                          'Kerr / free-carrier channel refactorises in every sweep (its lagged '
                                          "operator changes); iteration_method 'newton' reuses one factor per channel"))
    return issues


def _validate_physics(vctx, physics_spec, settings_values):
    """The shared FDFD checks (pairing, mirrors, materials, slot writers, resolution at every channel wavelength),
    the linear solver size rule, the mixing rules (+ undepleted validity / pump-depleted warnings) and overlapping
    media."""
    path = ('physics', physics_spec.name)
    return (_shared_validate(vctx, physics_spec, settings_values)
            + direct_solver_issues(vctx, physics_spec, settings_values, path)
            + _mixing_issues(vctx, physics_spec, settings_values, path)
            + _channel_phase_issues(vctx, physics_spec, settings_values, path)
            + _media_overlap_issues(vctx, physics_spec, path)
            + _optimization_issues(vctx, physics_spec, settings_values, path))


def _optimization_issues(vctx, physics_spec, settings_values, path):
    """Optimization study, pump_depleted: error for picard with a chi3 medium (its lagged Kerr / carrier operator;
    adjoint._check_differentiable)."""
    if vctx.study_type != OPTIMIZATION_STUDY or settings_values['coupling_mode'] != 'pump_depleted':
        return []
    if _enabled_features(physics_spec, _CHI3_FEATURE) and settings_values['iteration_method'] != 'newton':
        return [Issue('error', path, "pump_depleted optimization with a chi3 medium needs iteration_method 'newton' "
                                     '(picard keeps a lagged Kerr / free-carrier operator in the channel factors, '
                                     'which the fixed-point adjoint cannot transpose)')]
    return []


# ---- build ----
def _create(ctx, physics_spec, settings_values):
    """NonlinearHarmonicPhysics of the harmonic_channel features with the dispersive poles in every channel; the
    mixing table is built at finalize."""
    solver = NonlinearHarmonicPhysics(
        ctx.domain, _channel_specs(physics_spec, ctx.parameters), boundary_config=ctx.domain.boundary_config,
        linear_solver=ctx.solvers(physics_spec.name)['linear'], coupling_mode=settings_values['coupling_mode'],
        tolerance=settings_values['tolerance'], max_iterations=settings_values['max_iterations'],
        relaxation=settings_values['relaxation'], anderson_depth=settings_values['anderson_depth'],
        continuation_steps=settings_values['continuation_steps'], iteration_method=settings_values['iteration_method'])
    write_dispersive_materials(ctx, physics_spec, solver, solver.permittivity_arrays)
    follow_channel_wavelengths(ctx, solver, physics_spec, _channel_specs(physics_spec, ctx.parameters),
                               _CHANNEL_FEATURE, {_CHI2_FEATURE: 2, _CHI3_FEATURE: 3})
    return solver


def _mixing_table(spec, physics_spec, parameters, channels):
    """mixing.MixingTable of the media that resolve over `channels`, None without one (memory and time estimates)."""
    def resolve(params, raw):
        try:
            return resolve_values(params, raw, parameters)
        except ValueError:
            return None
    media = _media_tensors(resolve, physics_spec, channels, spec)
    return build_mixing_table(channels, media) if media else None


# run-time estimate guesses (calibrate from summary.json solvers.<physics>: counters sweeps / newton_gmres_iterations of
# a single nonlinear solve, adjoint_sweeps, roles.linear.counters gmres_iterations / recycled_solves): picard sweeps and
# Newton steps per continuation step, Jacobian products per Newton step, channel evaluations per Newton step (1 + the
# line-search backtracks), recycled GMRES iterations per Kerr-channel re-solve, products of the pump-depleted adjoint
PICARD_SWEEPS_GUESS = 15
NEWTON_STEPS_GUESS = 4               # selftests / examples: 3 - 21 products per single-step solve (median ~10)
NEWTON_PRODUCTS_PER_STEP_GUESS = 3
NEWTON_EVALUATIONS_PER_STEP_GUESS = 1.5
RECYCLED_GMRES_ITERATIONS_GUESS = 5
ADJOINT_PRODUCTS_GUESS = 20


def _term_ops(term, n_cells, slots=1):
    """Ops of one mixing term's density on the grid: per tensor component a chain of `order` complex products (cupy
    ufuncs); slots = the source slots differentiated (a Newton tangent: order)."""
    chain = term.order * max(len(term.components), 1) * slots
    return te.elementwise(n_cells * chain, 2, 1, COMPLEX128_BYTES, launches=chain)


def _over(outer, count, limit):
    """(total count, limit) of per-nonlinear-solve work over the outer solves (count, kind, limit); limit None when
    either has none."""
    outer_count, outer_kind, outer_limit = outer
    bound = outer_count if outer_kind != 'guess' else outer_limit
    return outer_count * count, (None if bound is None or limit is None else bound * limit)


def _time_estimate(settings_values, mesh, context):
    """Per nonlinear solve (the static solves; optimization: per iteration, bounded, + the adjoint) every channel's
    assembly and SuperLU factor ('linear' role) and its solves: undepleted one per channel; picard sweeps x channels
    (Kerr / carrier channels reassembled, solved by recycled GMRES) + Anderson mixing; newton evaluations x channels +
    Jacobian products x target channels; plus the polarisation densities."""
    physics_spec = context.physics_spec
    channels, _ = _model_channels(physics_spec, context.parameters)
    table = _mixing_table(context.spec, physics_spec, context.parameters, channels) if channels else None
    if table is None:
        return te.TimeEstimate(not_estimated=('channels or nonlinear media that do not resolve',))
    n_cells = float(mesh.n_cells)
    nnz = 5.0 * n_cells
    n_channels = len(channels)
    pump_depleted = settings_values['coupling_mode'] == 'pump_depleted'
    newton = pump_depleted and settings_values['iteration_method'] == 'newton'
    applied = table.terms if pump_depleted else table.undepleted_terms()
    carriers = pump_depleted and _with_free_carriers(physics_spec, context)
    every_channel = set(range(n_channels))
    targets = every_channel if carriers else {term.target for term in applied}
    kerr = set()
    if pump_depleted and not newton:   # KerrOperatorTerm channels (carriers: every channel)
        kerr = every_channel if carriers else {term.target for term in applied if term.kerr}
    store = n_cells * sum(len(channel.components) for channel in channels)
    hz_channels = sum(1 for channel in channels if channel.polarization == 'hz')
    density = [_term_ops(term, n_cells) for term in applied]
    density.append(te.elementwise(n_cells * hz_channels, 4, 2, COMPLEX128_BYTES, launches=max(4 * hz_channels, 1)))
    if carriers:   # G from the Kerr densities, N, the carrier polarisation of every channel
        density.append(te.elementwise(n_cells * n_channels, 8, 2, COMPLEX128_BYTES, launches=10))

    # per nonlinear solve: channel solves, density evaluations, picard sweeps / Newton Jacobian products (+ limits)
    steps, iteration_limit = int(settings_values['continuation_steps']), int(settings_values['max_iterations'])
    passes = passes_limit = 0.0
    if not pump_depleted:
        solves = solves_limit = float(n_channels)
        evaluations = evaluations_limit = 1.0
    elif newton:
        newton_steps = min(NEWTON_STEPS_GUESS, iteration_limit) * steps
        evaluations, evaluations_limit = steps + newton_steps * NEWTON_EVALUATIONS_PER_STEP_GUESS, None
        passes = newton_steps * min(NEWTON_PRODUCTS_PER_STEP_GUESS, GMRES_MAX_ITERATIONS)
        passes_limit = float(iteration_limit * steps * GMRES_MAX_ITERATIONS)
        sweep = sweep_values(physics_spec, context.parameters)
        if sweep is not None:   # every point of a power sweep (guesses)
            evaluations, passes = sweep_work(sweep, evaluations, passes)
        solves, solves_limit = evaluations * n_channels + passes * len(targets), None
    else:
        passes = evaluations = float(min(PICARD_SWEEPS_GUESS, iteration_limit) * steps)
        passes_limit = evaluations_limit = float(iteration_limit * steps)
        solves, solves_limit = evaluations * n_channels, evaluations_limit * n_channels
    recycled = len(kerr) * max(passes - 1.0, 0.0)   # the first sweep factorises
    recycled_limit = len(kerr) * max(passes_limit - 1.0, 0.0)
    # SuperLU / MUMPS / PARDISO factors are recycled by GMRES; a cuDSS / QR factor refactorises each Kerr re-solve
    recycles = resolved_back_end(context.solvers) in (None, 'auto', 'scipy_splu') + HOST_DIRECT_BACK_ENDS

    optimization = context.study.type == OPTIMIZATION_STUDY
    designs = outer = optimization_evaluations(context) if optimization else context.static_solves()
    if optimization:
        driven, most = tuned_solves(context, designs[0], designs[2])
        outer = driven, designs[1], most
    kind = 'guess' if pump_depleted or outer[1] == 'guess' else outer[1]
    single = outer[0] == 1.0 and outer[1] == 'exact'   # the cascade counters hold the last nonlinear solve only
    physics_counter = ('solvers', context.name, 'counters')
    role_counter = ('solvers', context.name, 'roles', 'linear', 'counters')
    # FDFDPhysics._assemble of a channel: the em_fdfd recipe's ops (host stream, calls, the gpu park upload / host
    # system download), the mean channel's transfer with both polarisations
    per_channel = [fdfd_assembly_ops(n_cells, channel.polarization) for channel in channels]
    if not all(isinstance(ops[-1], te.Transfer) for ops in per_channel):
        raise TypeError('nlfd time recipe: definition_fdfd.fdfd_assembly_ops must end with its te.Transfer')
    assembly_ops = per_channel[0][:-1] + (te.Transfer(sum(ops[-1].bytes for ops in per_channel) / n_channels),)
    channel_solves, channel_limit = _over(outer, solves, solves_limit)
    density_count, density_limit = _over(outer, evaluations, evaluations_limit)
    items = [te.TimeItem(CHANNEL_ASSEMBLY_ITEM, 'assembly', outer[0] * n_channels, outer[1], assembly_ops,
                         limit=_over(outer, n_channels, n_channels)[1]),
             te.TimeItem(CHANNEL_SOLVES_ITEM, 'solve', channel_solves, kind,
                         (te.elementwise(n_cells, 6, 4, COMPLEX128_BYTES, launches=12), te.PythonCalls(40)),
                         limit=channel_limit, counter=physics_counter + ('solves',)),
             te.TimeItem(DENSITIES_ITEM, 'evaluation', density_count, kind, tuple(density), limit=density_limit)]
    # iteration.real_gmres(single_basis=True) per product: CGS2 over half the complex64 restart basis on average (+ the
    # row read for its complex128 copy, the two complex64 projection copies of w written and read); complex128: the row
    # copy written, w read for the casts, subtracted twice (read, write) and its norm
    krylov = (te.elementwise(store, 2 * GMRES_RESTART + 3, 2, COMPLEX64_BYTES, launches=6),
              te.elementwise(store, 5, 3, COMPLEX128_BYTES, launches=6), te.Sync(2),
              te.PythonCalls(30 + 4 * n_channels))
    # the pump-depleted adjoint's real_gmres keeps the complex128 basis (adjoint.depleted_cotangents): CGS2 over half
    # of it on average, w subtracted in place
    krylov_double = (te.elementwise(store, 2 * GMRES_RESTART, 2, COMPLEX128_BYTES, launches=8), te.Sync(2),
                     te.PythonCalls(30 + 4 * n_channels))
    if newton:
        count, limit = _over(outer, passes, passes_limit if sweep is None else None)   # a fold adds points
        tangents = tuple(_term_ops(term, n_cells, slots=term.order) for term in applied)
        items.append(te.TimeItem(NEWTON_PRODUCTS_ITEM, 'product', count, 'guess', tangents + krylov,
                                 limit=limit, counter=physics_counter + ('newton_gmres_iterations',) if single else ()))
    elif pump_depleted:
        count, limit = _over(outer, passes, passes_limit)
        depth = int(settings_values['anderson_depth'])
        # iteration.AndersonMixer in complex64 units: dF read into the float64 Gram chunk copies (written, read: 2 units
        # per row) and dX, dF by the two combinations, their two float32 products and the two new history columns;
        # complex128 x / f / differences / mix
        anderson = (te.elementwise(store, 5 * depth + 2, 2 * depth + 4, COMPLEX64_BYTES, launches=6 + 2 * n_channels),
                    te.elementwise(store, 5, 2, COMPLEX128_BYTES, launches=6), te.Sync(2),
                    te.PythonCalls(20 + 4 * n_channels))
        items.append(te.TimeItem(ANDERSON_SWEEPS_ITEM, 'sweep', count, 'guess', anderson, limit=limit,
                                 counter=physics_counter + ('sweeps',) if single else ()))
    recycled_count, recycled_total_limit = _over(outer, recycled, recycled_limit)
    if recycled:
        kerr_ops = assembly_ops + (te.elementwise(n_cells, 6, 2, COMPLEX128_BYTES, launches=8),   # Kerr operator update
                                   te.Transfer(nnz * (COMPLEX128_BYTES + 4) + 2.0 * COMPLEX128_BYTES * n_cells))
    if recycled and not recycles:   # the role's recipe prices the refactorisation and solve of each re-solve
        items.append(te.TimeItem(KERR_REFACTORED_ITEM, 'solve', recycled_count, 'guess',
                                 kerr_ops, limit=recycled_total_limit))
    elif recycled:
        items.append(te.TimeItem(KERR_RECYCLED_ITEM, 'solve', recycled_count, 'guess',
                                 kerr_ops, limit=recycled_total_limit, counter=role_counter + ('recycled_solves',)))
        gmres = (te.HostSolve(n_cells, 2, True),
                 te.HostStream(nnz * (COMPLEX128_BYTES + 4) + 2.0 * RECYCLED_GMRES_ITERATIONS_GUESS * COMPLEX128_BYTES
                               * n_cells), te.PythonCalls(10))
        iteration_total_limit = (None if recycled_total_limit is None
                                 else recycled_total_limit * RECYCLE_MAX_ITERATIONS)
        items.append(te.TimeItem(RECYCLED_ITERATIONS_ITEM, 'iteration',
                                 recycled_count * RECYCLED_GMRES_ITERATIONS_GUESS, 'guess', gmres,
                                 limit=iteration_total_limit, counter=role_counter + ('gmres_iterations',)))

    not_estimated, adjoint_solves = (), 0.0
    if optimization:   # cascade adjoint: one transposed solve per channel; pump_depleted: GMRES of transposed sweeps
        gradient_ops = (te.elementwise(n_cells, 8, 3, COMPLEX128_BYTES, launches=12), te.PythonCalls(40))
        if follows_design(physics_spec):   # adjoint.add_factor_gradients: every term's density once more (per channel)
            gradient_ops += tuple(_term_ops(term, n_cells / n_channels) for term in applied)
        items.append(te.TimeItem(ADJOINT_GRADIENTS_ITEM, 'gradient', designs[0] * n_channels, designs[1], gradient_ops))
        sweeps_per_gradient = ADJOINT_PRODUCTS_GUESS + 2.0 if pump_depleted else 1.0
        adjoint_solves = designs[0] * n_channels * sweeps_per_gradient
        if pump_depleted:
            items.append(te.TimeItem(DEPLETED_ADJOINT_ITEM, 'sweep', designs[0] * sweeps_per_gradient, 'guess',
                                     tuple(density) + krylov_double, limit=designs[0] * (ADJOINT_MAX_PRODUCTS + 2.0),
                                     counter=physics_counter + ('adjoint_sweeps',)))
    elif _has_objective(physics_spec):
        not_estimated = ('adjoint sensitivity (computed when eps_sensitivity is read)',)
    refactorized = 0.0 if recycles else recycled_count   # Kerr re-solves on a factor GMRES cannot recycle
    factorizations, solves = outer[0] * n_channels + refactorized, (channel_solves - recycled_count + refactorized
                                                                     + adjoint_solves)
    if optimization and recycles and not pump_depleted:   # later designs and wavelengths: GMRES on the first factors
        iterations = 0.5 * RECYCLE_MAX_ITERATIONS
        kept_ops = (te.HostSolve(n_cells, 2, True),
                    te.HostStream(nnz * (COMPLEX128_BYTES + 4) + 2.0 * 0.5 * iterations * COMPLEX128_BYTES * n_cells),
                    te.PythonCalls(10))
        items.append(te.TimeItem(
            RECYCLED_ITERATIONS_ITEM, 'iteration', (solves - n_channels) * iterations, 'guess', kept_ops,
            limit=None if channel_limit is None else ((channel_limit + designs[2] * n_channels - n_channels)
                                                      * RECYCLE_MAX_ITERATIONS),
            counter=role_counter + ('gmres_iterations',)))
        factorizations = solves = float(n_channels)
    linear = context.solver_work('linear', unknowns=n_cells, nnz=nnz, value_bytes=COMPLEX128_BYTES,
                                 solves=solves, solves_kind=kind, factorizations=factorizations,
                                 factorizations_kind=outer[1] if not refactorized else 'guess')
    return te.combine((te.TimeEstimate(tuple(items), not_estimated), linear))


def _memory_estimate(settings_values, mesh, context):
    """Every channel's FDFD estimate (each keeps its own system and factor) + the shared zeros, PEC masks, the kept
    nonlinear run items and the density / absorbed-power / cascade-adjoint transient phases (comments); with resolved
    channels and media, the solve method over all of them (solve_method.nonlinear_method)."""
    physics_spec, n_cells = context.physics_spec, int(mesh.n_cells)
    channels, _ = _model_channels(physics_spec, context.parameters)
    channels = channels or ()
    raw_parts = [fdfd_memory_estimate(channel.polarization)(settings_values, mesh, context) for channel in channels]
    parts = [part.labelled(f'channel {channel.name}') for channel, part in zip(channels, raw_parts)]
    items = [('absent-polarisation zeros (float32)', FLOAT32_BYTES * n_cells)]
    if _enabled_features(physics_spec, 'pec_domain'):
        items.append((f'PEC masks ({len(channels)} channels x bool)', len(channels) * BOOL_BYTES * n_cells))
    # run items (kept): the channel field store, the cached polarisation densities (applied and diagnostic terms) and
    # hz face currents, the absorbed-power total; pump_depleted the forward iteration buffers (Anderson
    # history + Kerr operator terms (picard), Krylov basis + Newton vectors + tangent fields (newton)): freed after the
    # solve but alive across the channels' (re)assembly, so not a phase of their own. Transient phases: one density
    # evaluation, take_absorbed_power, the cascade adjoint (after the forward solve, systems assembled)
    if _coupled_carriers(context):   # two maps: float64 values, float32 n0, int8 factor, bool G > 0
        items.append(('coupled free carriers (2 x (float64 + float32 + int8 + bool))',
                      2 * (FLOAT64_BYTES + FLOAT32_BYTES + 2 * BOOL_BYTES) * n_cells))
    run_items, transient_items = [], []
    table = _mixing_table(context.spec, physics_spec, context.parameters, channels) if channels else None
    if table is None:
        return combine(parts + [MemoryEstimate.from_items(items, run_items=run_items, transient_items=transient_items)])
    pump_depleted = settings_values['coupling_mode'] == 'pump_depleted'
    newton = pump_depleted and settings_values['iteration_method'] == 'newton'
    applied_terms = table.terms if pump_depleted else table.undepleted_terms()
    applied = {term.target for term in applied_terms}
    diagnostic = set() if pump_depleted else {term.target for term in table.terms}   # pump: shared phasors
    components = sum(len(channels[target].components) for target in applied) + sum(
        len(channels[target].components) for target in diagnostic)
    n_hz_targets = sum(1 for target in applied if channels[target].polarization == 'hz')
    n_hz_sources = sum(1 for channel in channels if channel.polarization == 'hz')
    store_arrays = sum(len(channel.components) for channel in channels)
    store_item = (f'channel field store ({store_arrays} x complex128)', store_arrays * COMPLEX128_BYTES * n_cells)
    source_items = [(f'nonlinear polarisation densities ({components} x complex128)',
                     components * COMPLEX128_BYTES * n_cells),
                    (f'hz face currents ({2 * n_hz_targets} x complex128)',
                     2 * n_hz_targets * COMPLEX128_BYTES * n_cells)]
    areas_item = ('absorbed power total (float32; the cell areas are separable widths)', FLOAT32_BYTES * n_cells)
    # NonlinearPolarizationPhasor.density: centre_vector's new collocated hz fields + box products, freed
    density_item = ('nonlinear densities', 'density temporaries (collocated hz fields, box products)',
                    (2 * n_hz_sources + _DENSITY_TRANSIENT_ARRAYS) * COMPLEX128_BYTES * n_cells)
    iteration_items, kerr_targets = [], set()
    store_elements = store_arrays * n_cells
    newton_bytes = 0
    if newton:
        # iteration.real_gmres(single_basis=True): GMRES_RESTART + 1 complex64 basis rows; the Newton vectors, the
        # complex128 row handed to the Jacobian product and the complex64 projection copy of w
        newton_bytes = ((GMRES_RESTART + 1) * COMPLEX64_BYTES + (NEWTON_BUFFERS + 1) * COMPLEX128_BYTES
                        + COMPLEX64_BYTES) * store_elements
        # tangent product: centre fields at x (cached) and of v (2 per hz channel each), one target's dP and its hz
        # face currents
        tangent_arrays = 4 * n_hz_sources + 2 + 2
        iteration_items = [(f'Newton-Krylov basis ({GMRES_RESTART + 1} x the store, complex64) and vectors '
                            f'({NEWTON_BUFFERS + 1} x the store, complex128; + a complex64 projection copy)',
                            newton_bytes),
                           (f'Newton tangent fields ({tangent_arrays} x complex128)',
                            tangent_arrays * COMPLEX128_BYTES * n_cells)]
        if _enabled_features(physics_spec, POWER_SWEEP.name):
            iteration_items.append((f'power sweep vectors ({SWEEP_BUFFERS} x the store, complex128)',
                                    SWEEP_BUFFERS * COMPLEX128_BYTES * store_elements))
    elif pump_depleted:
        # iteration.AndersonMixer: the complex64 dX / dF history, the complex128 iterate buffers, the float32 history
        # product and (depth > 0) the float64 Gram chunk of _coefficients
        depth = int(settings_values['anderson_depth'])
        gram_chunk = depth * FLOAT64_BYTES * min(2 * store_elements, ANDERSON_GRAM_CHUNK) if depth else 0
        kerr_targets = {term.target for term in table.terms if term.kerr}
        if _with_free_carriers(physics_spec, context):
            kerr_targets = set(range(len(channels)))   # carriers: an operator term on every channel
        kerr_arrays = sum(_KERR_ARRAYS[channels[target].polarization] for target in kerr_targets)
        iteration_items = [(f'Anderson mixing (history {2 * depth} x the store, complex64; {_ANDERSON_BUFFERS} '
                            'complex128 buffers)',
                            (2 * depth * COMPLEX64_BYTES + _ANDERSON_BUFFERS * COMPLEX128_BYTES
                             + (COMPLEX64_BYTES if depth else 0)) * store_elements + gram_chunk),
                           (f'Kerr operator terms ({kerr_arrays} x complex128)',
                            kerr_arrays * COMPLEX128_BYTES * n_cells)]
    adjoint_run, adjoint_transient = [], []
    if _has_objective(physics_spec):   # one EpsSensitivity per physics (eps_r, eps_xx, eps_yy
        # + float32 density), computed when read
        n_gradients = 3 + int(designs_mixture(physics_spec))   # its share gradient
        adjoint_run.append((f'cascade adjoint gradients ({n_gradients} x float64 + float32)',
                            (n_gradients * FLOAT64_BYTES + FLOAT32_BYTES) * n_cells))
        temporaries = _CASCADE_ADJOINT_TEMPORARIES
        adjoint_transient.append(('cascade adjoint', f'cascade adjoint temporaries ({temporaries} x complex128, '
                                  'approximate)', temporaries * COMPLEX128_BYTES * n_cells))
        if pump_depleted:   # the complex128 GMRES (newton: beyond the freed Newton blocks, run items above)
            buffers = GMRES_RESTART + 1 + _ADJOINT_BUFFERS
            adjoint_bytes = buffers * store_elements * COMPLEX128_BYTES - newton_bytes
            if adjoint_bytes > 0:
                adjoint_transient.append(('cascade adjoint', f'pump-depleted adjoint GMRES basis and vectors '
                                          f'({buffers} x the store, complex128'
                                          f'{"; less the freed Newton buffers" if newton_bytes else ""})',
                                          adjoint_bytes))
    if pump_depleted:   # take_absorbed_power: lagged-loss and nonlinear absorption densities
        absorbed_items = [('absorbed power', 'absorbed-power temporaries (float64 + 4 x complex128)',
                           (FLOAT64_BYTES + 4 * COMPLEX128_BYTES) * n_cells)]
        if _enabled_features(physics_spec, SHEET_NONLINEARITY.name):   # sheet SPM / XPM tap scatter
            absorbed_items.append(('absorbed power', 'sheet absorption scatter (complex128 + float64)',
                                   (COMPLEX128_BYTES + FLOAT64_BYTES) * n_cells))
    else:   # undepleted: the float64 total, its float32 cast and one hz channel's collocated centre fields
        absorbed_items = [('absorbed power', 'absorbed-power temporaries (float64 + float32 + hz centre fields)',
                           (FLOAT64_BYTES + FLOAT32_BYTES + (2 * COMPLEX128_BYTES if n_hz_sources else 0)) * n_cells)]
    search_items = retune_items(context, mesh, n_cells)
    run_items = [store_item, *source_items, areas_item, *iteration_items, *adjoint_run, *search_items]
    transient_items = [density_item, *adjoint_transient, *absorbed_items]
    estimate = combine(parts + [MemoryEstimate.from_items(items, run_items=run_items, transient_items=transient_items)])
    # the solve method's labels per step (the channels' FDFD items by what they hold: _channel_step_labels)
    labels = _channel_step_labels(raw_parts, parts)
    labels['solve'] += [store_item[0]] + [HeldObject(label, until='solve') for label, _ in search_items]
    labels.update(
        sources=[label for label, _ in source_items] + [HeldObject(density_item[1], until='sources')],
        iterate=[HeldObject(label, until='iterate') for label, _ in iteration_items],
        fields=[areas_item[0]] + [HeldObject(label, until='fields') for _, label, _ in absorbed_items],
        adjoint=None if not adjoint_run else [label for label, _ in adjoint_run]
        + [HeldObject(label, until='adjoint') for _, label, _ in adjoint_transient])
    linear = (context.solvers or {}).get('linear')
    back_end = expected_back_end({} if linear is None else linear.values,
                                 solver_backend(context.spec), n_unknowns=n_cells)   # the runtime's 'auto' rule
    # D A is symmetric unless a channel carries a Bloch phase or a material a gyration (as em_fdfd's driven solve)
    general = (any(wavenumber != 0.0 for channel in channels for wavenumber in channel.bloch_k)
               or bool(context.material_sets(GYRATION_Z)))
    method = nonlinear_method(
        channels=[(channel.name, 2.0 * math.pi * C0 / channel.omega) for channel in channels],
        order=[channels[index].name for index in solve_order(channels)], n_cells=n_cells, back_end=back_end,
        symmetric=not general, settings=settings_values, optimization=context.spec.study.type == OPTIMIZATION_STUDY,
        kerr=bool(kerr_targets), recycles=back_end in ('scipy_splu',) + HOST_DIRECT_BACK_ENDS, labels=labels,
        polarizations=sorted({channel.polarization for channel in channels}),
        power_sweep=(sweep_values(physics_spec, context.parameters) or {}).get('method') if newton else None)
    return estimate.with_methods((method,))   # zero-byte items (no hz channel, no Kerr term) were dropped by the parts


# the channel FDFD estimate's solution item (em.memory_estimates.fdfd_memory_estimate 'solution and face fields (...)'):
# made by the channel's solve, not its assembly; _channel_step_labels raises when no item starts so
_CHANNEL_SOLUTION_ITEM = 'solution and face fields'


def _channel_step_labels(raw_parts, parts) -> dict:
    """Labels of the channels' FDFD estimate items (parts = raw_parts labelled per channel) by the solve step making
    them: 'assembled' (system, assembly phase), 'factor' (the 'linear' job's items, host copies, cuDSS factors and
    refresh), 'solve' (solutions, solve vectors); kept build items need none (held from the build)."""
    tag = SOLVER_ITEM_PREFIX.format(role='linear')
    steps = {'assembled': [], 'factor': [], 'solve': []}
    for raw, part in zip(raw_parts, parts):
        solutions = 0
        for (label, _), (labelled, _) in zip(raw.run_items, part.run_items):
            if label.startswith(_CHANNEL_SOLUTION_ITEM):
                steps['solve'].append(labelled)
                solutions += 1
            else:
                steps['factor' if label.startswith(tag) else 'assembled'].append(labelled)
        if solutions != 1:
            raise ValueError(f"nlfd solve method: a channel's FDFD estimate books {solutions} run items starting "
                             f"'{_CHANNEL_SOLUTION_ITEM}', one expected (its label changed: update "
                             '_CHANNEL_SOLUTION_ITEM)')
        steps['factor'] += [label for label, _ in part.host_items + part.external_items]
        for (phase, _, _), (_, labelled, _) in zip(raw.transient_items + raw.external_transient_items,
                                                  part.transient_items + part.external_transient_items):
            if phase == ASSEMBLY_PHASE:
                steps['assembled'].append(HeldObject(labelled, until='assemble'))
            elif phase == CUDSS_REFACTOR_PHASE:
                steps['factor'].append(HeldObject(labelled, until='factorise'))
            else:   # direct_estimates.CUDSS_SOLVE_PHASE: one solve's vectors
                steps['solve'].append(HeldObject(labelled, until='solve'))
    return steps


def _scalar_outputs(settings_values, physics_spec):
    names = [f'power_exchange_{name}' for name in _channel_names(physics_spec) if is_identifier(name)]
    return tuple(dict.fromkeys(names + ['power_exchange_imbalance', 'nonlinear_absorption', 'raman_absorption',
                                        'raman_photon_imbalance',
                                        'free_carrier_absorption', 'peak_carrier_density', 'iterations', 'residual',
                                        'depletion_left_out']))


_SCALAR_OUTPUTS_HELP = (
    'power_exchange_<channel> (W/m): time-averaged power the applied mixing terms (and free carriers) deliver to that '
    'channel, W_k = (omega_k / 2) sum_cells A Im(conj(E_k) . P_k); > 0 = gains (generated channel), < 0 = loses '
    '(depleted pump, pump_depleted only), 0 on inputs undepleted. power_exchange_imbalance (1): |sum_k W_k| / sum_k '
    '|W_k| over the whole mixing table, ~1e-12 for real Kleinman-symmetric tensors whatever the fields: an '
    'implementation check, not convergence (larger for general / non-Kleinman d, per-process or Miller factors, Im '
    'chi3 and carriers, where the sum is the nonlinear loss; the Raman heat is taken out of the sum). '
    'nonlinear_absorption (W/m): -sum_k W_k of every applied mixing term of the media and sheets (TPA, incl. '
    'Im chi3 of FWM / THG, and the Raman heat; a non-symmetric tensor adds its imbalance; '
    '0 undepleted). raman_absorption (W/m): the share of it that stimulated Raman scattering '
    'leaves in the lattice (0 undepleted or without raman); raman_photon_imbalance (1): |sum_k W_k / '
    'omega_k| / sum_k |W_k / omega_k| of the Raman part, ~1e-12 (each scattered photon goes from one channel to '
    'another): an implementation check. free_carrier_absorption (W/m): -W of the carrier '
    'polarisation over every channel (> 0 absorbs; also of carriers a semiconductor_em_free_carriers coupling '
    'brings). peak_carrier_density (1/m^3): the largest steady-state N of the media with free_carriers. '
    'iterations (1): sweeps or Newton steps of the last solve (1 undepleted, summed over continuation steps); '
    "residual (1): the last iterate's largest relative channel change (0 undepleted); "
    'depletion_left_out (1): undepleted, the share of the power of a driven channel that the conversion would take (or '
    'add), the largest over the channels: about the relative error of the generated powers, a warning above '
    f'{DEPLETION_WARN_SHARE:g}; above 1 more light comes out than goes in (0 pump_depleted).')
_DESCRIPTION = (
    '2D frequency-domain chi2 / chi3 mixing between harmonic channels: every harmonic_channel feature is one '
    'em_fdfd_ez or em_fdfd_hz solve at its own frequency on the shared mesh and materials (phase matching from the '
    'material dispersion). chi2_medium / chi3_medium add the nonlinear polarisation as a phasor source of the target '
    'channels (exp(+j omega t), P = eps0 2^(1-n) sum chi : E..E); surface_chi2 (selection interface) and '
    'sheet_nonlinearity (2D material on a line) add surface polarisations. coupling_mode: undepleted (one pass in '
    'rank order) or pump_depleted (self-consistent; picard may not converge for high-gain parametric or bistable '
    'cavities: newton). Sources and monitors are the em_fdfd_ez / _hz features with a channel param; fields and '
    'powers are absolute and per unit z length (2D SHG efficiency P_2w / P_w^2 in m/W). Each channel factorises its '
    'own operator (host SuperLU, MUMPS or PARDISO memory adds up per channel). Studies: nonlinear_frequency_domain '
    '(one snapshot per channel), optimization (design_region on the shared permittivity and, with design_response, the '
    'strength of the media on its cells; poling_design for the domain signs of chi2 media; adjoint_objective and '
    'intensity_objective on the channels; pump_depleted needs newton with a chi3 medium). Output fields of the shown '
    'channel: phasors of both polarisations (the other reads 0), nonlinear_polarization_abs |P_NL|, poling, '
    'carrier_density (0 without carriers), eps_sensitivity (adjoint of the adjoint_objective features), '
    'design_density. Couplings: permittivity '
    'writers (thermo-optic) act on every channel; em_heat_joule reads the absorbed power of every channel (linear '
    'q_abs plus the exact TPA and free-carrier absorption, the same for picard and newton) into a background heat '
    'physics (solution feedback rounds); em_semiconductor_two_photon_generation hands the pairs of two-photon '
    'absorption to drift_diffusion and semiconductor_em_free_carriers brings its N, P back as index and loss of every '
    'channel. Bloch phase and mirror parity per channel: see harmonic_channel. Instance '
    "usually 'nl'.")

EM_FDFD_NONLINEAR = PhysicsType(
    name=TYPE_NAME,
    label='Nonlinear optics, frequency domain (2D, harmonic channels)',
    family=EM_FAMILY,
    group='em',
    spaces_2d=('planar',),
    default_instance_name='nl',
    description=_DESCRIPTION,
    summary='Light in 2D at several wavelengths coupled by second- or third-order nonlinear materials: second and '
            'third harmonic, sum and difference frequencies, Kerr effect and parametric gain, with quasi phase '
            'matching by periodic poling.',
    settings=_SETTINGS,
    features=(_HARMONIC_CHANNEL, _CHI2_MEDIUM, _CHI3_MEDIUM, SURFACE_CHI2, SHEET_NONLINEARITY, POWER_SWEEP, _PEC_DOMAIN,
              _CONDUCTING_SHEET, _DESIGN_REGION, POLING_DESIGN,
              *(_channel_feature_type(name) for name in _CHANNEL_FEATURE_NAMES)),
    material_properties=_MATERIAL_PROPERTIES,
    unset_values=em_unset_values(_MATERIAL_PROPERTIES, _SLOT_ARRAYS, ('pec_domain', 'design_region'),
                                 wavelengths=_channel_wavelengths, converted=_channel_wavelengths),
    material_schema=EM_MATERIAL_SCHEMAS['modes'],
    state_fields=tuple(_Q_ABS_INFO if name == 'q_abs' else replace(NONLINEAR_FIELD_INFOS[name], primary=False)
                       for name in _STATE_FIELD_NAMES),
    output_fields=tuple(NONLINEAR_FIELD_INFOS.values()),
    source_slots=source_slot_docs(_SLOT_ARRAYS),
    supported_studies=(NONLINEAR_STUDY, OPTIMIZATION_STUDY),
    default_study={'type': NONLINEAR_STUDY},
    uses_dispersion=True,
    create=_create,
    domain_requirements=quasi_static_domain_requirements,
    shortest_wavelength=_shortest_channel_wavelength,
    validate=_validate_physics,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help=_SCALAR_OUTPUTS_HELP,
    solver_roles={'linear': DIRECT_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # cpu: the channels' scipy assembly / SuperLU, numpy sources
)


def _selftest_cases():
    """The CPU and GPU SelfTestCases of NLFD-chi, last the CPU vs GPU ones (imported on the first registry.selftests())."""
    from .selftests import NLFD_CPU_SELFTESTS, NLFD_GPU_SELFTESTS
    from .selftests_adjoint import CASCADE_ADJOINT_SELFTESTS
    from .selftests_backend import NLFD_BACKEND_SELFTESTS
    from .selftests_continuation import CONTINUATION_SELFTESTS
    from .selftests_design import DESIGN_SELFTESTS
    from .selftests_feedback import FEEDBACK_SELFTESTS
    from .selftests_library import LIBRARY_SELFTESTS
    from .selftests_raman import RAMAN_SELFTESTS
    from .selftests_sheets import SHEET_CPU_SELFTESTS, SHEET_GPU_SELFTESTS
    from .selftests_sheets_bloch import SHEET_BLOCH_SELFTESTS
    return (NLFD_CPU_SELFTESTS + NLFD_GPU_SELFTESTS + FEEDBACK_SELFTESTS + CASCADE_ADJOINT_SELFTESTS
            + SHEET_CPU_SELFTESTS + SHEET_GPU_SELFTESTS + SHEET_BLOCH_SELFTESTS + LIBRARY_SELFTESTS
            + RAMAN_SELFTESTS
            + CONTINUATION_SELFTESTS + DESIGN_SELFTESTS
            + NLFD_BACKEND_SELFTESTS)


def register(registry):
    """Register em_fdfd_nonlinear, its goals, then the selftest loader."""
    registry.register_physics(EM_FDFD_NONLINEAR)
    registry.register_goals(NONLINEAR_OPTICS_GOALS)
    registry.register_selftests(_selftest_cases)
