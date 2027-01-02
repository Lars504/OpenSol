"""Model features 'nonlinear_medium' (Kerr, two-photon absorption, its free carriers; nonlinear3d) and 'gain_medium'
(four-level gain; gain3d) of em_fdtd_3d: params (those of the 2D types, same names, units and meaning), apply,
validation and memory estimates; definition.py appends NONLINEAR_FEATURES_3D."""
from dataclasses import replace

from ...core.memory_estimate import BOOL_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate
from ...model.schema import FeatureType, Issue, feature_path, refusal_issue
from ...model.varied_values import stays_idle
from ..em.definition_common import _q_accum_referenced, raw_settings
from ..em.definition_nonlinear import (_ENGINE_PARAMS, _GAIN_ENGINE_PARAMS, FEATURE_NAME, GAIN_FEATURE_NAME,
                                       _gain_params, _params, _validate, _validate_gain, library_kerr_of_build)
from ..em.library_nonlinear import MATERIAL_CHOICE, with_library_kerr
from .definition_design3d import has_design
from .gain3d import GAIN_BYTES_PER_CELL, GAIN_LAUNCHES
from .nonlinear3d import STRENGTH_LIMIT, SWEEPS

_PLANAR_ONLY = ('d_eff', 'poling')   # one scalar per component is no crystal response in 3D
_PUMP_IN_3D = dict(
    tip='Vacuum wavelength of the strong light: it sets the photon energy of the carriers it creates and, in a '
        'dispersive material, the refractive index the nonlinear values refer to.\n\nUse the source wavelength.',
    help='Each absorbed photon pair (2 hbar omega) creates one carrier pair; n0^2 of a material with poles is taken '
         'here (also without carriers). Use the source centre wavelength (validation notes a mismatch with carriers); '
         'unused without free-carrier values in a material without poles.')
_NONLINEAR_PARAMS = tuple(replace(param, **_PUMP_IN_3D) if param.name == 'pump_wavelength' else param
                          for param in _params() if param.name not in _PLANAR_ONLY)
_NONLINEAR_NAMES = tuple(name for name in _ENGINE_PARAMS if name not in _PLANAR_ONLY)
_GAIN_PARAMS_3D = tuple(
    replace(param, min_exclusive=True, help=param.help + ' 0 is refused: the line would have no finite peak gain.')
    if param.name == 'linewidth' else param for param in _gain_params())
_LINEAR_FACES = {'plane_wave_source': 'plane wave', 'mode_source': 'mode source', 'mode_monitor': 'mode monitor',
                 'gaussian_beam_source': 'Gaussian beam', 'focused_beam_source': 'focused beam',
                 'far_field': 'far field'}
# launches per step of definition._FEATURE_LAUNCHES: start value, (cells, faces) per sweep, E^n / carriers
NONLINEAR_LAUNCHES_3D = {FEATURE_NAME: 2 + 2 * SWEEPS, GAIN_FEATURE_NAME: GAIN_LAUNCHES}


def _apply(ctx, solver, feature_spec, values, selection):
    values = library_kerr_of_build(ctx, feature_spec, values)
    solver.add_nonlinear(ctx.domain_mask(selection.entities),
                         **{name: float(values[name]) for name in _NONLINEAR_NAMES})
    return None


def _apply_gain(ctx, solver, feature_spec, values, selection):
    solver.add_gain(ctx.domain_mask(selection.entities), **{name: float(values[name]) for name in _GAIN_ENGINE_PARAMS})
    return None


def _medium_issues(vctx, physics_spec, path, feature_type):
    """What a medium cannot be combined with in 3D (build twins: nonlinear3d.check_medium, physics3d): a Bloch phase
    along z (x and y: the shared 2D check), design regions; info: features that know the linear medium only."""
    issues = []
    settings = raw_settings(physics_spec)
    k_z = settings.get('bloch_kz')
    if settings.get('bc_z_lo') == settings.get('bc_z_hi') == 'periodic' and isinstance(k_z, (int, float)) and k_z != 0:
        issues.append(Issue('error', path, f'a {feature_type} is not available with a Bloch wave vector k != 0 (its '
                                           'response to the real field would mix the +k and -k parts of the complex '
                                           'field); set bloch_kz to 0'))
    if has_design(physics_spec):
        issues.append(Issue('error', path, f'a {feature_type} cannot be combined with a design or shape region of '
                                           'em_fdtd_3d: the adjoint gradient knows linear media only'))
    faces = sorted({_LINEAR_FACES[feature.type] for feature in physics_spec.features
                    if feature.enabled and feature.type in _LINEAR_FACES})
    if faces:
        issues.append(Issue('info', path, f"the waves of {', '.join(faces)} are computed for the linear materials: "
                                          'keep their planes outside the medium, or the field small there'))
    return issues


def _validate_nonlinear(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _medium_issues(vctx, physics_spec, path, FEATURE_NAME)
    # the 2D checks (study, Bloch k, carriers, pump); d_eff does not exist here: a value keeps their text about it out
    issues += _validate(vctx, physics_spec, feature_spec, {**values, 'd_eff': 1.0})
    try:
        values = with_library_kerr(vctx.spec, feature_spec.selection, values)
    except ValueError:
        return issues   # reported by _validate
    n2, tpa, fcd = (values.get(name) for name in ('n2', 'tpa_beta', 'fcd_coefficient'))
    if not all(isinstance(value, (int, float)) for value in (n2, tpa, fcd)):
        return issues
    if n2 == 0 and tpa == 0 and stays_idle(vctx, feature_spec.params, ('n2', 'tpa_beta')):
        issues.append(Issue('warning', path, 'n2 and tpa_beta are 0: the medium is linear (free carriers come only '
                                             'from two-photon absorption)'))
    if (n2 < 0 or (fcd > 0 and tpa > 0)) and vctx.spec.solver_defaults.conformal_boundaries is True and any(
            feature.enabled and feature.type == 'pec_domain' for feature in physics_spec.features):
        issues.append(refusal_issue(
            vctx.spec, path, 'a medium that lowers its index (n2 < 0, free-carrier index change) with '
            'conformal_boundaries: the time-step floor of the cut conductor faces is set for the linear permittivity; '
            'switch conformal_boundaries off', 'the run is stable only while no strong field meets the conductor '
            'inside the medium'))
    return issues


def _validate_gain_medium(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    return (_medium_issues(vctx, physics_spec, path, GAIN_FEATURE_NAME)
            + _validate_gain(vctx, physics_spec, feature_spec, values))


def _positive(values, name) -> bool:
    return isinstance(values.get(name), (int, float)) and values[name] > 0


def _nonlinear_memory(values, n_selected_cells, mesh, context):
    """NonlinearMedia3D on the selection's box: P (3), index change, chi3; with two-photon absorption E^n (3),
    conductivity, c_tpa and, while absorption is tracked, its share of the loss box; with carriers four coefficients and
    the float64 density. Library data (kerr_data 'material') count as absorbing."""
    lossy = _positive(values, 'tpa_beta') or values.get('kerr_data') == MATERIAL_CHOICE
    carriers = lossy and (_positive(values, 'fca_cross_section') or _positive(values, 'fcd_coefficient'))
    cells = int(n_selected_cells)
    per_cell = (5 + 5 * lossy + 4 * carriers) * FLOAT32_BYTES + FLOAT64_BYTES * carriers
    parts = 'P, chi3, index' + (', E^n, two-photon' if lossy else '') + (', carriers' if carriers else '')
    items, host_items = [(f'nonlinear medium ({parts})', per_cell * cells)], ()
    physics_spec = context.physics_spec
    if lossy and (raw_settings(physics_spec).get('track_absorption') is True
                  or _q_accum_referenced(context.spec, physics_spec.name, context.registry)):
        items.append(('absorption accumulator of the nonlinear medium (float32)', FLOAT32_BYTES * cells))
        host_items = (('last absorption window of the nonlinear medium (float32)', FLOAT32_BYTES * cells),)
    # full-grid selection mask and its axis scans; per medium cell the ids, n0^2, eps margin and mask temporaries
    return MemoryEstimate.from_items(items, build_extra=2 * BOOL_BYTES * int(mesh.n_cells) + 5 * FLOAT32_BYTES * cells,
                                     host_items=host_items)


def _gain_memory(values, n_selected_cells, mesh):
    return MemoryEstimate.from_items(
        (('gain medium (P, dP, four float64 populations, work)', GAIN_BYTES_PER_CELL * int(n_selected_cells)),),
        build_extra=2 * BOOL_BYTES * int(mesh.n_cells) + FLOAT64_BYTES * int(n_selected_cells))


NONLINEAR_FEATURES_3D = (
    FeatureType(
        FEATURE_NAME, 'Nonlinear medium', 'domain_condition', 'domain', params=_NONLINEAR_PARAMS,
        summary='Makes the selected domains respond to intense light: an intensity-dependent refractive index (Kerr), '
                'two-photon absorption, and the free carriers it creates, which absorb and lower the index. Time '
                'domain only.',
        description='Kerr effect, two-photon absorption (TPA) and TPA free carriers on the selected cells (later '
                    'features win on overlaps), on top of the linear material, its poles included: P = eps0 (chi3 '
                    '|E|^2 + delta eps(N)) E and J = (c_tpa |E|^2 + sigma(N)) E with the whole vector field, |E|^2 = '
                    'Ex^2 + Ey^2 + Ez^2 (isotropic instantaneous response: a circular wave sees 2/3 of the n2 and beta '
                    'of a linear one; no crystal anisotropy, no Raman part). |E|^2 and N live in the cells and act on '
                    'the faces by volume shares, so a lossless medium conserves a discrete energy. n0^2 = mean of '
                    'eps_xx, eps_yy, eps_zz + the poles at pump_wavelength, read at every material change. Solved '
                    f'implicitly after the linear step ({SWEEPS} passes over the medium box). The time step stays '
                    'that of the linear model; an index drop (n2 < 0, carriers) beyond its margin stops the run, and '
                    'a change of the permittivity '
                    f'above {STRENGTH_LIMIT:g} of it is refused (model_check overrides). TPA and carrier absorption '
                    'count as absorbed power. Output field carrier_density. Memory per cell of the selection box: 20 '
                    'B, 40 B with TPA, 64 B with carriers. Works with cpml, mirrors, k = 0 periodic faces, conductors '
                    'and subpixel smoothing (which averages the linear part only). Not with: Bloch k != 0, '
                    'half_storage, design regions, materials with off-diagonal permittivity (eps_xy ...) in or beside '
                    'it. frequency_domain study: refused (model_check overrides). Resolve the third harmonic (>= 10 '
                    'cells per wavelength / 3) or it aliases. No second-order term: a crystal needs its tensor '
                    '(em_fdfd_3d chi2_medium on tetrahedra).',
        apply=_apply, validate=_validate_nonlinear, memory_estimate=_nonlinear_memory, memory_estimate_context=True,
        precisions=('single',)),
    FeatureType(
        GAIN_FEATURE_NAME, 'Gain medium', 'domain_condition', 'domain', params=_GAIN_PARAMS_3D,
        summary='Makes the selected domains amplify light near a transition wavelength, as a pumped laser medium with '
                'four energy levels. Time domain only.',
        description='Four-level two-electron gain medium (Chang and Taflove, Opt. Express 12, 3827, 2004) on the '
                    'selected cells: d2P/dt2 + gamma dP/dt + omega_a^2 P = kappa (N1 - N2) E, kappa = 6 pi eps0 c^3 / '
                    '(omega_a^2 tau_21), for E_x, E_y, E_z on their faces, coupled to the rate equations of N0..N3 in '
                    'the cells (pump W_p N0 -> N3, decays N3 -> N2 -> N1 -> N0, stimulated transitions (E . dP/dt) / '
                    '(hbar omega_a)): all polarisations saturate the same atoms, and every photon given or taken moves '
                    'one electron. N2 > N1 amplifies, N1 > N2 absorbs. Overlapping regions are two species. Output '
                    'field population_inversion = N2 - N1 (1/m^3). Not in absorbed power. The Courant check of the '
                    'build includes the line at full density. Memory 61 B per cell of the selection box. Combinations '
                    'and refusals as nonlinear_medium (both may cover the same cells).',
        apply=_apply_gain, validate=_validate_gain_medium, memory_estimate=_gain_memory, precisions=('single',)),
)
