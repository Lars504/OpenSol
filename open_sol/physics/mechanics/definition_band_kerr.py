"""Model-layer definitions of the solid_mechanics_3d band_dispersion and kerr_coefficients features (tetrahedra): their
params, apply / result / validate, memory estimates and the time items definition3d adds to the eigenfrequency study
recipe."""
from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH
from ...core.memory_estimate import MemoryEstimate
from ...fem.diffusion import lagrange_entries_per_dof
from ...model.definition_helpers import element_order, evaluates_to, merged_materials
from ...model.schema import FeatureType, Issue, Param, feature_path
from ...solvers.direct_estimates import mesh_superlu_bytes
from .definition_common import (LOAD_FEATURES, MODAL_STUDIES, _solid_settings, background_context, modal_kept_count,
                                solid_part)
from .materials import LOSS_ARRAYS, PRESTRESS_ARRAYS_3D

BAND_FEATURE = 'band_dispersion'
KERR_FEATURE = 'kerr_coefficients'
BAND_ITEM = 'band_dispersion bordered pencil factors (per resonance)'
KERR_ITEM = 'kerr_coefficients static condensation (per Bloch wavenumber)'
_STUDIES_TEXT = ' / '.join(MODAL_STUDIES)
_COMPLEX_BYTES = 16
_INDEX_BYTES = 4
_BAND_VECTORS = 12                        # complex work vectors per mode (mode, drive, response, iteration)


# ---- shared checks ----
def _modal_refusals(vctx, physics_spec, feature, settings) -> list:
    """Errors of both features: piezoelectric, an elastic PML, a mechanical_loss_factor (complex or coupled pencils);
    a warning outside the modal studies."""
    path = feature_path(physics_spec, feature)
    issues = []
    if vctx.study_type not in MODAL_STUDIES:
        issues.append(Issue('warning', path, f'{feature.type} is evaluated only after an {_STUDIES_TEXT} study (the '
                                             f'solid runs {vctx.study_type}): its result will be missing'))
    refused = []
    if settings.get('piezoelectric'):
        refused.append('a piezoelectric solid')
    if any(name.startswith('pml_') and value is True for name, value in settings.items()):
        refused.append('an elastic PML')
    lossy = [material.name for material, properties, _ in merged_materials(vctx)
             if properties is not None and material.selection
             and evaluates_to(properties.get(LOSS_ARRAYS[0]), vctx.parameters, lambda value: value != 0.0)]
    if lossy:
        refused.append(f"{LOSS_ARRAYS[0]} (material(s) {', '.join(lossy)}: complex modes)")
    if refused:
        issues.append(Issue('error', path, f"{feature.type} needs real modes of a Hermitian elastic pencil, not "
                                           f"{', '.join(refused)}"))
    return issues


# ---- band_dispersion ----
_BAND_PARAMS = (
    Param('axis', 'choice', 'x', label='Wave axis', choices=('x', 'y', 'z'),
          help='Periodic axis the band is differentiated along (periodic_<axis> on): k is bloch_k<axis> and the '
               'derivatives are d/dk of omega at the other wavenumbers fixed.',
          tip='Direction of propagation: the periodic axis of the waveguide cell.'),
    Param('degeneracy_tolerance', 'float', 1e-6, label='Degeneracy tolerance', unit='1', min=0.0, max=0.1,
          help='Relative gap |omega_j^2 - omega^2| / omega^2 below which a band counts as degenerate with another '
               '(listed, or found by inverse iteration on the bordered factor): its row is NaN with a warning (a '
               'degenerate pair has no derivative of one band alone; near it the curvature ~ coupling^2 / gap).',
          tip='How close two bands may come before their derivatives are reported as undefined (NaN).'),
)


def _apply_band(ctx, solver, feature_spec, values, selection):
    from .band_dispersion import BandDispersion
    return BandDispersion(feature_spec.name, values['axis'], values['degeneracy_tolerance'])


def _band_result(session, solver, runtime, feature_spec, options):
    return runtime.table(solver)


def _validate_band(vctx, physics_spec, feature_spec, values):
    """Warning outside the modal studies; errors off a periodic axis and for complex / coupled pencils."""
    vctx = background_context(vctx, physics_spec)
    settings = _solid_settings(vctx, physics_spec)
    issues = _modal_refusals(vctx, physics_spec, feature_spec, settings)
    axis = values['axis']
    if not settings.get(f'periodic_{axis}'):
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            f'{BAND_FEATURE} differentiates the Bloch bands along axis {axis}: set periodic_{axis} on '
                            '(a unit cell along that axis)'))
    return issues


def _vector_unknowns(mesh, context) -> tuple:
    """(vector unknowns 3 (n_nodes [+ n_edges]), stored CSR entries, element order) of the solid on a tetrahedron
    MeshEstimate (fixed rows kept: an upper bound)."""
    order = element_order(_solid_settings(context, context.physics_spec))
    scalar = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    unknowns = 3 * scalar
    return unknowns, int(3 * lagrange_entries_per_dof(mesh, order) * unknowns), order


def _factor_bytes(mesh, context, order, unknowns, entries, complex_values) -> int:
    """Host bytes of one SuperLU of the vector operator."""
    settings_values = _solid_settings(context, context.physics_spec)
    return mesh_superlu_bytes(mesh, order, unknowns, entries, components=3,
                              periodic=tuple(bool(settings_values.get(f'periodic_{axis}')) for axis in 'xyz'),
                              part=solid_part(context.spec, mesh, settings_values), complex_values=complex_values)


def _band_memory(values, n_selected_cells, mesh, context):
    """Host items of one band_dispersion evaluation (uncalibrated): the reduced complex K, M and their
    shifted copy, the four commutators (a share of K's entries), one complex bordered SuperLU at a time (counted
    fill) and the work vectors."""
    unknowns, entries, order = _vector_unknowns(mesh, context)
    csr = (_COMPLEX_BYTES + _INDEX_BYTES) * entries
    return MemoryEstimate.from_items(host_items=(
        ('band_dispersion reduced complex K, M and the shifted pencil', 3 * csr),
        ('band_dispersion commutators [N, K], [N, M] (twice)', csr),
        ('band_dispersion complex bordered SuperLU factor (counted fill)',
         _factor_bytes(mesh, context, order, unknowns, entries, complex_values=True)),
        ('band_dispersion work vectors', _BAND_VECTORS * _COMPLEX_BYTES * unknowns)))


def band_dispersion_feature():
    """The band_dispersion FeatureType (tetrahedra)."""
    from .band_dispersion import DEGENERACY_ITERATIONS, TABLE_COLUMNS
    return FeatureType(
        BAND_FEATURE, 'Band dispersion (group velocity, GVD)', 'monitor', None, params=_BAND_PARAMS,
        result_kind='table',
        summary='Gives the group velocity and the group-velocity dispersion of every band of a periodic waveguide '
                'cell at its Bloch wavenumber, as exact derivatives of the computed bands (no finite differences).',
        description=(
            'Exact first and second derivatives d omega / dk, d^2 omega / dk^2 along the periodic `axis` of every band '
            'of the last eigenfrequency (or optomechanics) solve of a Bloch cell, tetrahedra only: the k-derivative of '
            "the Bloch prolongation (each image row carries e^{-j k L n}) gives A' = j L P^H [N, K] P and A'' = -L^2 "
            "P^H [N, [N, K]] P (B likewise with M), lambda' = x^H (A' - lambda B') x and lambda'' from one bordered "
            'solve [[A - lambda B, B x], [x^H B, 0]] per mode (one complex host SuperLU each, at the first read). '
            'Convention: u(x + L) = u(x) e^{-j k L}, exp(+j omega t), so a wave e^{j(omega t - k x)}; group_velocity '
            '> 0 carries energy towards +axis. These are derivatives of the discrete band (same mesh and holds): a '
            'centred difference of solves at k +- dk converges to them. Result \'table\', one row per resonance: '
            f"{', '.join(TABLE_COLUMNS)} (1, Hz, rad/m, m/s, m^2/s, s^2/m, 1, 1): wavenumber = bloch_k<axis>, "
            'group_velocity = d omega / dk, dispersion_curvature = d^2 omega / dk^2, gvd_beta2 = d^2 k / d omega^2 = '
            '-curvature / v_g^3 (< 0 anomalous; NaN where v_g = 0: k L = 0 or pi gives real modes and v_g = 0 '
            'exactly), relative_gap = the gap |omega_j^2 - omega^2| / omega^2 to the nearest other band (the listed '
            f'ones, or an upper bound from {DEGENERACY_ITERATIONS} inverse iterations on the bordered factor), band = '
            'the number of the band counted from zero frequency, by which a sweep over k joins the rows. A '
            'degenerate pair (relative_gap < degeneracy_tolerance or a singular bordered factor) gives NaN with a '
            "warning naming it. Extras axis, period [m], degeneracy_tolerance, warnings, selected_resonance. Needs "
            'undamped modes: not with piezoelectric, an elastic PML or a mechanical_loss_factor. Versus a swept k: a '
            "derived value with source '<physics>.<this feature>', expression group_velocity (or gvd_beta2), "
            'operation at, at = 0 (the first resonance).'),
        apply=_apply_band, result=_band_result, validate=_validate_band, memory_estimate=_band_memory,
        memory_estimate_context=True, grids=(TETRAHEDRON_MESH,))


# ---- kerr_coefficients ----
_KERR_PARAMS = (
    Param('mode_numbers', 'float_list', [1.0], label='Modes', unit='1', min=1.0, max=1000.0,
          help='Resonance numbers of the modes in play: distinct integers >= 1, the 1-based rows of the '
               'eigenfrequency solve, each at most the resonances the study keeps. They are removed from the static '
               'complement and enter the averaging dynamically (finite bodies; Bloch cells at k = 0); the other modes '
               'follow statically.',
          tip='Which vibration modes to analyse, by their number in the resonance list (1 = the first one found).'),
    Param('cross_terms', 'bool', True, label='Cross terms',
          help='Rows for every ordered pair (i, j) of the listed modes: the shift of mode i per |A_j|^2 (cross-Kerr, '
               'XPM).',
          tip='Also compute how each listed mode shifts the frequency of the others.'),
    Param('counter_propagating', 'bool', False, label='Counter-propagating twin',
          help='Bloch cells only: a row per mode with its counter-propagating twin phi* at -k (partner -i): the '
               'cross-Kerr of two waves running in opposite directions (2 x the self coefficient with static '
               'condensation), and phase_coefficient where 4 k L = 0 modulo 2 pi. Refused at k L = 0, pi (real '
               'modes: the twin is the mode itself).',
          tip='Also compute the coupling of each travelling wave with the same wave running the other way.'),
)


def _apply_kerr(ctx, solver, feature_spec, values, selection):
    from ...core.mirror import mirror_faces
    from .kerr import KerrCoefficients
    return KerrCoefficients(feature_spec.name, values['mode_numbers'], values['cross_terms'],
                            values['counter_propagating'], unfold=2.0 ** len(mirror_faces(ctx.spec)))


def _kerr_result(session, solver, runtime, feature_spec, options):
    return runtime.table(solver)


def _validate_kerr(vctx, physics_spec, feature_spec, values):
    """Warning outside the modal studies; errors for complex / coupled pencils, a prestressed pencil (stress_stiffening,
    geometric_nonlinearity with loads or initial stress: the coefficients are about the undeformed state), more than one
    periodic axis, counter_propagating without one, mode numbers that are no distinct integers or exceed the kept
    resonances."""
    vctx = background_context(vctx, physics_spec)
    path = feature_path(physics_spec, feature_spec)
    settings = _solid_settings(vctx, physics_spec)
    issues = _modal_refusals(vctx, physics_spec, feature_spec, settings)
    if settings.get('stress_stiffening'):
        issues.append(Issue('error', path, f'{KERR_FEATURE} is about the undeformed, stress-free state: turn '
                                           'stress_stiffening off (its pencil carries K_sigma of a static state)'))
    if settings.get('geometric_nonlinearity'):
        loads = sorted({feature.type for feature in physics_spec.features
                        if feature.enabled and feature.type in LOAD_FEATURES})
        stressed = [material.name for material, properties, _ in merged_materials(vctx)
                    if properties is not None and material.selection
                    and any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0)
                            for name in PRESTRESS_ARRAYS_3D)]
        if loads or stressed:
            what = ', '.join([*loads, *(f"initial stress of '{name}'" for name in stressed)])
            issues.append(Issue('error', path, f'{KERR_FEATURE} is about the undeformed, stress-free state: with '
                                               f'geometric_nonlinearity the modes linearise about the static state of '
                                               f'{what}'))
    periodic = [axis for axis in 'xyz' if settings.get(f'periodic_{axis}')]
    if len(periodic) > 1:
        issues.append(Issue('error', path, f"{KERR_FEATURE} needs at most one periodic axis (a waveguide cell), got "
                                           f"{', '.join(periodic)}"))
    if values['counter_propagating'] and not periodic:
        issues.append(Issue('error', path, f'{KERR_FEATURE}: counter_propagating needs a Bloch cell (a periodic axis)'))
    modes = list(values.get('mode_numbers') or ())
    if not modes:
        issues.append(Issue('error', path, f'{KERR_FEATURE} lists no mode in mode_numbers'))
    elif any(number != int(number) for number in modes) or len(set(modes)) != len(modes):
        issues.append(Issue('error', path, f'{KERR_FEATURE}: mode_numbers must be distinct integers, got '
                                           f"{', '.join(f'{number:g}' for number in modes)}"))
    elif vctx.study_type in MODAL_STUDIES and max(modes) > (kept := modal_kept_count(vctx)):
        issues.append(Issue('error', path, f'{KERR_FEATURE}: mode {int(max(modes))} exceeds the {kept} resonance(s) '
                                           'the study keeps: raise n_resonances'))
    return issues


def _kerr_counts(values, periodic) -> tuple:
    """(modes, force vectors, Bloch wavenumber spaces) of one kerr_coefficients feature."""
    modes = len(values.get('mode_numbers') or ()) or 1
    pairs = modes * (modes - 1) // 2 if values.get('cross_terms') else 0
    return modes, 2 * modes + 2 * pairs, 2 if periodic else 1


def _kerr_memory(values, n_selected_cells, mesh, context):
    """Host items of one kerr_coefficients evaluation (uncalibrated): the quadratic force vectors and their
    reduced copies and static responses, per Bloch wavenumber space the reduced K(q), M(q) and one bordered SuperLU
    (complex in a cell; both spaces kept while the rows are formed)."""
    unknowns, entries, order = _vector_unknowns(mesh, context)
    periodic = any(_solid_settings(context, context.physics_spec).get(f'periodic_{axis}') for axis in 'xyz')
    modes, forces, spaces = _kerr_counts(values, periodic)
    csr = (_COMPLEX_BYTES + _INDEX_BYTES) * entries
    factor = _factor_bytes(mesh, context, order, unknowns, entries, complex_values=periodic)
    return MemoryEstimate.from_items(host_items=(
        ('kerr_coefficients modes, quadratic forces, reduced forces and static responses',
         (2 * modes + 3 * forces * spaces) * _COMPLEX_BYTES * unknowns),
        ('kerr_coefficients reduced K(q), M(q) per Bloch wavenumber', 3 * csr * spaces),
        ('kerr_coefficients bordered SuperLU factors (counted fill)', factor * spaces)))


def kerr_coefficients_feature():
    """The kerr_coefficients FeatureType (tetrahedra)."""
    from .kerr import TABLE_COLUMNS
    return FeatureType(
        KERR_FEATURE, 'Kerr coefficients (amplitude-dependent frequency)', 'monitor', None, params=_KERR_PARAMS,
        result_kind='table',
        summary='Gives how much the frequency of each listed mode shifts per squared amplitude and per stored energy '
                '(self- and cross-Kerr) from the geometric nonlinearity of its strain, for resonators and for '
                'travelling waves of a periodic waveguide cell (with the NLS gamma).',
        description=(
            'Perturbative Kerr coefficients of the listed modes of the last eigenfrequency solve, tetrahedra only, '
            'about the undeformed stress-free state (geometric_nonlinearity is not needed: the Green-Lagrange cubic '
            'and quartic strain energies are formed from the modes; with it on, no load or initial stress may deform '
            'the static state). The quadratic forces of each time channel are condensed statically on the '
            'complement of the rigid motions and of the modes in play of their Bloch wavenumber (one bordered host '
            'SuperLU per '
            'wavenumber: a finite body one, a cell 0 and 2 k), the modes in play enter dynamically (a finite body: the '
            'listed modes; a cell: the listed ones at k = 0), and rotating-wave averaging gives omega_i = omega_i0 (1 '
            '+ kappa_ii |A_i|^2 + kappa_ij |A_j|^2) with |A| the peak nodal displacement amplitude of each mode (the '
            'solver normalisation, peak node |u| = 1 m). A single real mode gives the Duffing backbone (= '
            "duffing_coefficients' backbone_coefficient up to its fit). Result 'table', one row per (mode, partner): "
            f"{', '.join(TABLE_COLUMNS)} (1, 1, Hz, rad/m, m/s, 1/m^2, rad/(s J), 1/(W m), kg, J/m^2, 1, 1/m^2; a "
            'Bloch cell: shift_per_energy rad m/(s J) per energy per unit length, energy_coefficient J/m^3): partner '
            '= the mode whose amplitude shifts this one (its own number: self; -i: the counter-propagating twin phi* '
            'at -k), kerr_coefficient = kappa_ij [1/m^2] (> 0 hardening), energy_coefficient = E_j / |A_j|^2 = 1/2 '
            'omega_j^2 m_j (time-averaged total energy; the unfolded body: x 2 per mirror plane; a cell: per unit '
            'length), shift_per_energy = d omega_i / d E_j = omega_i kappa_ij / energy_coefficient_j, gamma_nls = '
            '-shift_per_energy / (|v_g,i| |v_g,j|) [1/(W m)] (Agrawal convention i dA/dz - beta2 / 2 d^2A/dT^2 + gamma '
            '|A|^2 A = 0 with power P = |v_g| E per length; hardening gives gamma < 0; bright solitons where gamma '
            "beta2 < 0 with band_dispersion's gvd_beta2; NaN for a finite body or v_g = 0), group_velocity of mode i "
            '(cells; NaN otherwise), modal_mass = phi_i^H M phi_i (the drawn part / one cell), inertia_ratio = the '
            'largest Omega^2 w^H M w / w^H K w of its static responses (<< 1: the static condensation holds; near 1: '
            'an unlisted mode near a channel frequency, list it or distrust the row), phase_coefficient = 4 |p| / k_i '
            'of the phase-sensitive A_i^2 A_j*^2 term where it survives the averaging (the twin at 4 k L = 0 mod 2 '
            'pi; NaN for a degenerate listed pair, 0 elsewhere). Extras axis, period [m], unfold, warnings, '
            'selected_resonance. Not with piezoelectric, an elastic PML, a mechanical_loss_factor, stress_stiffening, '
            'more than one periodic axis or a cell with 3 k L = 0 mod 2 pi (k L != 0). kappa versus a parameter: a '
            "derived value with source '<physics>.<this feature>', expression kerr_coefficient, operation at, at = 0 "
            '(the first row).'),
        apply=_apply_kerr, result=_kerr_result, validate=_validate_kerr, memory_estimate=_kerr_memory,
        memory_estimate_context=True, grids=(TETRAHEDRON_MESH,))


# ---- time items (definition3d._tetrahedra_time_estimate, modal studies) ----
def band_kerr_time(context, unknowns, resonances, periodic, lu_scale, solve_scale):
    """TimeEstimate of the enabled band_dispersion / kerr_coefficients features of the solid (evaluated at the first
    result read after the eigenfrequency solve): per resonance one complex host SuperLU of the bordered pencil and 1 +
    DEGENERACY_ITERATIONS solves; per Kerr wavenumber space one host SuperLU (complex in a cell) and a solve per force.
    resonances: definition_helpers.kept_resonance_count; lu_scale / solve_scale: the tetrahedra vector stiffness over
    the 7-point 3D curves; None without such features."""
    from ...model.schema import resolve_values
    from .band_dispersion import DEGENERACY_ITERATIONS
    items = []
    for feature in context.physics_spec.features:
        if not feature.enabled or feature.type not in (BAND_FEATURE, KERR_FEATURE):
            continue
        if feature.type == BAND_FEATURE:
            items.append(te.TimeItem(BAND_ITEM, 'factorisation', **resonances,
                                     ops=(te.HostLU(unknowns, dimensions=3, complex=True, scale=lu_scale),
                                      te.HostSolve(unknowns, dimensions=3, complex=True,
                                                   rhs=1 + DEGENERACY_ITERATIONS, scale=solve_scale))))
            continue
        try:
            values = resolve_values(_KERR_PARAMS, feature.params, context.parameters)
        except (KeyError, ValueError, TypeError):   # reported by validate
            continue
        _, forces, spaces = _kerr_counts(values, periodic)
        items.append(te.TimeItem(KERR_ITEM, 'factorisation', float(spaces), 'bounded',
                                 (te.HostLU(unknowns, dimensions=3, complex=periodic, scale=lu_scale),
                                  te.HostSolve(unknowns, dimensions=3, complex=periodic, rhs=forces,
                                               scale=solve_scale))))
    return te.TimeEstimate(tuple(items)) if items else None
