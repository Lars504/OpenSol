"""Model-layer pieces of the magnetic_fields_transient thin layers, thin gaps and impedance boundaries
(transient_surfaces.py in the solver): the thin_layer and impedance_boundary feature types (the AC types' params, the
impedance fit band added; the thin_gap type is the magnetostatics one), their table result, the validation warnings
(a sheet thicker than half its skin depth at the step's frequency, an admittance fit above FIT_TOLERANCE or a band
that misses the step's frequency range), the scalar names and the memory / time items. Imported by
definition_transient.py; magnetic_fields_transient_3d (definition_transient3d.py) shares the fit params, the table
result, the scalar names and the warnings (surface_warnings). No solver imports (the fit module is pure numpy, scipy
inside its function)."""
import math
from dataclasses import replace

from ...core import time_estimate as te
from ...core.constants import MU0
from ...core.memory_estimate import FLOAT64_BYTES, INT64_BYTES
from ...model.definition_helpers import numpy_calls, plain_number
from ...model.schema import Issue, Param, feature_path
from .definition_ac import MAGNETIC_AC_FEATURES
from .surface_impedance_fit import DEFAULT_POLES, FIT_TOLERANCE, MAX_POLES

THIN_LAYER_FEATURE, IMPEDANCE_FEATURE, THIN_GAP_FEATURE = 'thin_layer', 'impedance_boundary', 'thin_gap'
SURFACE_LOSS_FEATURES = frozenset({THIN_LAYER_FEATURE, IMPEDANCE_FEATURE})   # scalar <feature>_loss each
SURFACE_FEATURES = SURFACE_LOSS_FEATURES | {THIN_GAP_FEATURE}
SHEET_DEPTH_FRACTION = 0.5   # warn above d = this x the skin depth at f = 1 / (2 pi time_step)
DEFAULT_F_MIN, DEFAULT_F_MAX = 10.0, 1e5   # Hz, the default fit band (= solver_transient_fem.add_impedance_boundary)

_AC_BY_NAME = {feature.name: feature for feature in MAGNETIC_AC_FEATURES}

_THIN_LAYER_DESCRIPTION = (
    'Triangle mesh only. A conducting and / or magnetic sheet (thickness d, conductivity sigma, relative_permeability '
    'mu_r) too thin to mesh, on the outlines of the selected domain objects (outline parts on the window edge are '
    'dropped) and on whole selected outer faces. Low-order thin-sheet model in time: the two sides get separate '
    'potentials (doubled nodes along the sheet) coupled by the tangential reluctance (nu / d) [[1, -1], [-1, 1]] and '
    'the sheet eddy current sigma d [[1/3, 1/6], [1/6, 1/3]] dA/dt (A linear through the thickness): the low-frequency '
    "limit of magnetic_fields_ac's exact two-port, valid while d is small against the skin depth of the fastest "
    'field change (a warning above d = delta / 2 at f = 1 / (2 pi time_step)). sigma = 0: a magnetic sheet carrying '
    'the tangential flux mu0 mu_r d H_t. On an outer face the sheet is one-sided with backing behind it: insulation '
    '(A = 0 behind) or symmetry (H_t = 0 behind: the half of a sheet twice as thick on a mirror plane); the face must '
    'have no other condition (no magnetic_field, external_field or model mirror plane). The material drawn under the '
    'line is not reduced by d. A sheet may not touch the moving band, an impedance_boundary conductor or a thin_gap; '
    'open sheet ends close on single-valued nodes. Result table [feature, loss, energy, dissipated] at the latest '
    'step (loss rate [W], stored energy [J], cumulative loss [J]; planar for the thickness, axisymmetric whole rings, '
    'x 2 per model mirror plane) and scalar <feature>_loss; the loss is not in eddy_loss but in surface_loss_energy '
    'and the heat of magnetic_transient_heat_loss (half into the elements on each side; an outer-face sheet: the '
    'element beside it). Not beside a periodic condition. In a periodic_steady_state study each harmonic uses '
    "magnetic_fields_ac's exact two-port instead (no thin-sheet limit; loss and energy are period means). Field plots "
    'show the first side of the doubled nodes.')
_IMPEDANCE_DESCRIPTION = (
    'Triangle mesh only. Leontovich surface of a good conductor (conductivity sigma, relative_permeability mu_r) whose '
    'skin depth is small against its size and radius of curvature, in time: the half-space admittance H_t = kappa '
    'sqrt(s) A (kappa = sqrt(sigma / (mu0 mu_r))) is fitted over [f_min, f_max] by a Foster RL ladder a0 + b s + sum '
    'r_k s / (s + p_k) with n_poles branches (non-negative least squares on log-spaced poles: passive, positive stored '
    'energy and loss), one auxiliary state per branch and boundary node, stepped with the time scheme. The fit error '
    '(max relative error over the band) is in the result; a warning above 1 %, and when the band misses the step '
    'frequency 1 / (2 pi time_step) or the run length 1 / (2 pi duration): outside the band the conductor is that of '
    'the fit (a0, b). On the selected domain objects the conductor elements leave the solve (no field inside, A = 0 '
    'on their interior nodes) and their outline against the solved region carries the impedance; on selected outer '
    'faces the conductor lies beyond the window (the face must have no other condition). Result table [feature, '
    'loss, energy, dissipated] at the latest step and scalar <feature>_loss (not in eddy_loss: in '
    'surface_loss_energy and the heat of magnetic_transient_heat_loss, into the conductor elements along an outline, '
    'or on an outer face into the element beside it). The conductor may not overlap coils, solid conductors, '
    'superconductors, core_loss regions, the moving band, a bh_loop point or a thin_layer. Not beside a periodic '
    'condition. In a periodic_steady_state study each harmonic uses the exact surface admittance instead of the fit '
    '(0 at dc; f_min, f_max and n_poles unused; loss and energy are period means).')
SURFACE_SCALARS_HELP = (
    'per enabled thin_layer / impedance_boundary <feature>_loss [W] (its loss rate at the latest step) and '
    'surface_loss_energy [J] (their cumulative loss, a term of energy_balance_error: input_energy - magnetic_energy - '
    '... - surface_loss_energy; their stored energy and a thin_gap\'s join magnetic_energy)')


def _apply_thin_layer(ctx, solver, feature_spec, values, selection):
    """Interior sheet on the selected objects' outlines, one-sided sheet on the selected outer faces."""
    edges = ctx.boundary_edges(list(selection.objects)) if selection.objects else ()
    return solver.add_thin_layer(feature_spec.name, edges, outer_faces=tuple(selection.outer_faces),
                                 thickness=values['thickness'], sigma=values['conductivity'],
                                 mu_r=values['relative_permeability'], backing=values['backing'])


def _apply_impedance_boundary(ctx, solver, feature_spec, values, selection):
    """The selected objects become excluded conductors (impedance on their outline), outer faces one-sided."""
    mask = ctx.domain_mask(list(selection.objects)) if selection.objects else None
    return solver.add_impedance_boundary(feature_spec.name, conductor_mask=mask,
                                         outer_faces=tuple(selection.outer_faces), sigma=values['conductivity'],
                                         mu_r=values['relative_permeability'], f_min=values['f_min'],
                                         f_max=values['f_max'], n_poles=values['n_poles'])


def surface_layer_result(session, solver, layer, feature_spec, options):
    """One table row [feature, loss, energy, dissipated] of the latest step (an impedance boundary also fit_error)."""
    result = solver.layer_results(layer)
    return {'kind': 'table', 'columns': ['feature', 'loss', 'energy', 'dissipated'], 'units': ['', 'W', 'J', 'J'],
            'rows': [[layer.name, result['loss'], result['energy'], result['dissipated']]], **result}


IMPEDANCE_FIT_PARAMS = (
    Param('f_min', 'float', DEFAULT_F_MIN, label='Lowest fitted frequency', unit='Hz', min=0.0, min_exclusive=True,
          help='Lower end of the band over which kappa sqrt(s) is fitted; below it the boundary keeps the fit (its '
               'constant a0: a resistive-inductive floor). Cover 1 / (2 pi duration).',
          tip='Slowest field change the surface impedance must be accurate for.'),
    Param('f_max', 'float', DEFAULT_F_MAX, label='Highest fitted frequency', unit='Hz', min=0.0, min_exclusive=True,
          help='Upper end of the fit band; cover 1 / (2 pi time_step) (the backward-Euler step evaluates the fit at '
               'real s ~ 1 / time_step).',
          tip='Fastest field change the surface impedance must be accurate for.'),
    Param('n_poles', 'int', DEFAULT_POLES, label='Fit branches', min=1, max=MAX_POLES,
          help='Foster RL branches of the fit (one auxiliary state each per boundary node); about 2 per decade of the '
               'band keep the error below 1 %.',
          tip='More branches: a more accurate fit over a wider band, a little more memory.'))

TRANSIENT_SURFACE_FEATURES = (
    replace(_AC_BY_NAME[THIN_LAYER_FEATURE],
            summary='A metal sheet or foil too thin to mesh on domain outlines or outer faces: shields changing fields '
                    'with its eddy currents and reports its loss.',
            description=_THIN_LAYER_DESCRIPTION, apply=_apply_thin_layer, result=surface_layer_result),
    replace(_AC_BY_NAME[IMPEDANCE_FEATURE], params=_AC_BY_NAME[IMPEDANCE_FEATURE].params + IMPEDANCE_FIT_PARAMS,
            summary='Replaces a good conductor by its surface: the field stays out of it apart from a thin skin '
                    'layer, whose loss is reported. Saves meshing the skin depth.',
            description=_IMPEDANCE_DESCRIPTION, apply=_apply_impedance_boundary, result=surface_layer_result),
    _AC_BY_NAME[THIN_GAP_FEATURE],   # the magnetostatics type (add_thin_gap: a constant stiffness in time)
)


def _enabled_surfaces(physics_spec, types) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type in types]


def finite_feature_number(feature, name, default, parameters):
    value = plain_number(feature.params.get(name, default), parameters)
    return None if value is None or not math.isfinite(value) else value


def surface_issues(vctx, physics_spec, settings_values, face_features, mirrors) -> list:
    """Errors: an outer face of a thin_layer / impedance_boundary also selected by another face feature
    (face_features: the type's face conditions and external_field, whose 'all' holds every face) or a model mirror
    plane (mirrors), two of them on one face, f_min >= f_max (literal values). Warnings of the thin layers (d >
    SHEET_DEPTH_FRACTION x delta at f = 1 / (2 pi time_step)) and impedance boundaries (fit error above
    FIT_TOLERANCE; f_max below 1 / (2 pi time_step); f_min above 1 / (2 pi duration))."""
    from ...model.definition_helpers import enabled_feature_entities
    issues = []
    owners = {}
    for feature, entities in enabled_feature_entities(vctx, physics_spec, set(face_features) | SURFACE_LOSS_FEATURES):
        faces = ('x_lo', 'x_hi', 'y_lo', 'y_hi') if 'all' in entities else entities
        for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi'):
            if face in faces:
                owners.setdefault(face, []).append(feature)
    for face, features in owners.items():
        surfaces = [feature for feature in features if feature.type in SURFACE_LOSS_FEATURES]
        if not surfaces:
            continue
        others = [feature.name for feature in features if feature is not surfaces[0]]
        if others or face in mirrors:
            what = ', '.join(others) if others else 'the model mirror plane'
            issues.append(Issue('error', feature_path(physics_spec, surfaces[0]),
                                f'outer face {face} carries this one-sided surface term and {what}: the face must '
                                'have no other condition (no insulation, magnetic_field, symmetry, external_field, '
                                'mirror plane or second surface feature)'))
    return issues + surface_warnings(vctx, physics_spec, settings_values)


def surface_warnings(vctx, physics_spec, settings_values) -> list:
    """The time-step checks of the enabled thin_layer / impedance_boundary features (2D and 3D transient types):
    warnings of a sheet thicker than SHEET_DEPTH_FRACTION x delta at f = 1 / (2 pi time_step), a fit error above
    FIT_TOLERANCE, f_max below 1 / (2 pi time_step) and f_min above 1 / (2 pi duration); an error for f_min >=
    f_max. None in a periodic_steady_state study (exact per-harmonic blocks there)."""
    from .definition_periodic import is_periodic_study
    from .surface_impedance_fit import fit_sqrt_admittance   # (pure numpy; scipy inside the fit)
    if is_periodic_study(vctx.spec):
        return []   # harmonic balance: exact per-harmonic blocks, no time step and no fit
    issues = []
    parameters = vctx.parameters
    time_step = plain_number((settings_values or {}).get('time_step'), parameters)
    step_frequency = 1.0 / (2.0 * math.pi * time_step) if time_step and time_step > 0.0 else None
    study = getattr(vctx.spec, 'study', None)
    duration = plain_number(((getattr(study, 'settings', None) or {}).get('duration')), parameters)
    for feature in _enabled_surfaces(physics_spec, SURFACE_LOSS_FEATURES):
        path = feature_path(physics_spec, feature)
        sigma = finite_feature_number(feature, 'conductivity', 5.8e7, parameters)
        mu_r = finite_feature_number(feature, 'relative_permeability', 1.0, parameters)
        if feature.type == THIN_LAYER_FEATURE:
            thickness = finite_feature_number(feature, 'thickness', 1e-4, parameters)
            if None in (sigma, mu_r, thickness) or step_frequency is None or not (sigma > 0.0 and mu_r > 0.0):
                continue
            depth = math.sqrt(2.0 * time_step / (MU0 * mu_r * sigma))   # delta at omega = 1 / time_step
            if thickness > SHEET_DEPTH_FRACTION * depth:
                issues.append(Issue('warning', path,
                                    f'thickness {thickness:.3g} m exceeds half the skin depth {depth:.3g} m at the '
                                    f'step frequency 1 / (2 pi time_step) = {step_frequency:.3g} Hz: the low-order '
                                    'sheet model (A linear through the sheet) misses the diffusion inside it for '
                                    'field changes that fast; mesh the sheet as a conductor, or use the AC type '
                                    '(exact through the sheet) for a sine drive'))
            continue
        f_min, f_max = (finite_feature_number(feature, name, default, parameters)
                        for name, default in (('f_min', DEFAULT_F_MIN), ('f_max', DEFAULT_F_MAX)))
        poles = finite_feature_number(feature, 'n_poles', DEFAULT_POLES, parameters)
        if None in (f_min, f_max, poles):
            continue
        if not 0.0 < f_min < f_max:
            issues.append(Issue('error', path, f'the fit band needs 0 < f_min < f_max, got f_min = {f_min:g} Hz, '
                                               f'f_max = {f_max:g} Hz'))
            continue
        if not 1 <= int(poles) <= MAX_POLES:
            continue   # the param bounds report it
        fit = fit_sqrt_admittance(float(f_min), float(f_max), int(poles))
        if fit.max_relative_error > FIT_TOLERANCE:
            issues.append(Issue('warning', path,
                                f'the {int(poles)}-branch admittance fit over {f_min:g} .. {f_max:g} Hz has a max '
                                f'relative error of {100.0 * fit.max_relative_error:.2g} % (above '
                                f'{100.0 * FIT_TOLERANCE:g} %): raise n_poles or narrow the band'))
        if step_frequency is not None and f_max < step_frequency:
            issues.append(Issue('warning', path,
                                f'f_max = {f_max:g} Hz lies below the step frequency 1 / (2 pi time_step) = '
                                f'{step_frequency:.3g} Hz: each step evaluates the fit beyond its band (a field '
                                'change within a step meets the fit, not the conductor); raise f_max'))
        if duration and duration > 0.0 and f_min > 1.0 / (2.0 * math.pi * duration):
            issues.append(Issue('warning', path,
                                f'f_min = {f_min:g} Hz lies above 1 / (2 pi duration) = '
                                f'{1.0 / (2.0 * math.pi * duration):.3g} Hz: the slow end of the run (the field '
                                'soaking into the conductor) meets the fit below its band; lower f_min'))
    return issues


def surface_scalar_names(physics_spec) -> list:
    """<feature>_loss per enabled thin_layer / impedance_boundary, then surface_loss_energy (with any of them)."""
    names = [f'{feature.name}_loss' for feature in _enabled_surfaces(physics_spec, SURFACE_LOSS_FEATURES)]
    return names + ['surface_loss_energy'] if names else names


# memory and time per surface edge (counted from transient_surfaces; uncalibrated)
_SHEET_EDGE_VALUES = 4 * 16 + 16   # float64 per interior sheet edge: K, D, the cached blocks, accept temporaries (4 x
                                   # 4 x 4), its 4 local and 2 heated dofs; + the slot map (16 int64)
_ONE_SIDED_EDGE_VALUES = 4 * 4 + 8  # outer-face sheet, gap or impedance edge: blocks 2 x 2 likewise
_BRANCH_EDGE_VALUES = 10           # float64 per branch and impedance edge: states now / previous / new, history, local
                                   # states and their traced copies (2 + 2), squares
_SURFACE_STEP_BYTES_PER_EDGE = 900   # per step: the history load, the force at the residual evaluations, the
                                     # operator blocks on the pattern, the accepted step's work and heat (per 2 x 2)
_SURFACE_NUMPY_CALLS = 60            # per feature and step


def edge_counts(context, mesh) -> tuple:
    """(interior sheet edges, one-sided edges, impedance edge x branch products, features) of the enabled surface
    features: outline edges of the built mesh, else bounding-box perimeters (domain objects) or lengths (lines) /
    dx_min; outer faces their side lengths / dx_min."""
    from ...model.geometry import bounding_box, resolve_geometry
    spacing = float(getattr(mesh, 'dx_min', 0.0) or 0.0)
    features = _enabled_surfaces(context.physics_spec, SURFACE_FEATURES)
    if not (features and spacing > 0.0):
        return 0.0, 0.0, 0.0, len(features)
    try:
        shapes = resolve_geometry(context.spec, context.parameters, errors={})
    except (ValueError, KeyError, TypeError):   # reported by validate
        shapes = {}
    domain = context.spec.domain
    face_length = {'x_lo': domain.size_y, 'x_hi': domain.size_y, 'y_lo': domain.size_x, 'y_hi': domain.size_x}
    interior = one_sided = branches = 0.0
    for feature in features:
        inside = faces = 0.0
        for name in feature.selection:
            if name in face_length:
                faces += float(face_length[name]) / spacing
                continue
            outline = mesh.outline_edges.get(name)
            if outline is None and name in shapes:
                x0, y0, x1, y1 = bounding_box(name, shapes)
                size = (2.0 * ((x1 - x0) + (y1 - y0)) if feature.type != THIN_GAP_FEATURE
                        else math.hypot(x1 - x0, y1 - y0))
                outline = size / spacing if math.isfinite(size) else 0.0
            inside += float(outline or 0.0)
        if feature.type == THIN_LAYER_FEATURE:
            interior += inside
            one_sided += faces
        else:
            one_sided += inside + faces
        if feature.type == IMPEDANCE_FEATURE:
            poles = finite_feature_number(feature, 'n_poles', DEFAULT_POLES, context.parameters) or DEFAULT_POLES
            branches += (inside + faces) * poles
    return interior, one_sided, branches, len(features)


def surface_memory_items(context, mesh) -> tuple:
    """Host memory items of the surface terms (blocks, dof maps, pattern slots, the impedance branch states) and the
    extra dofs of the sheet split (one copy per interior sheet edge, the DOF vectors around it); () without any."""
    interior, one_sided, branches, count = edge_counts(context, mesh)
    if not count:
        return ()
    items = (('thin layers / gaps / impedance boundaries: edge blocks and slot maps (host, uncalibrated)',
              int(FLOAT64_BYTES * (_SHEET_EDGE_VALUES * interior + _ONE_SIDED_EDGE_VALUES * one_sided))),
             ('thin-layer dof copies (doubled sheet nodes) and their dof vectors (host)',
              int((16 * FLOAT64_BYTES + 2 * INT64_BYTES) * interior)))
    if branches:
        items += (('impedance-boundary branch states (host float64)', int(FLOAT64_BYTES * _BRANCH_EDGE_VALUES
                                                                          * branches)),)
    return items


def surface_time_items(context, mesh, evaluations, evaluations_kind) -> list:
    """Per step: the surface terms' history load, forces (per residual evaluation), operator blocks and the
    accepted step's bookkeeping (host streams over their edges); [] without any."""
    interior, one_sided, branches, count = edge_counts(context, mesh)
    if not count:
        return []
    edges = 4.0 * interior + one_sided + 2.0 * branches   # 2 x 2 edge-block equivalents
    return [te.TimeItem('thin layers, gaps and impedance boundaries', 'evaluation', evaluations, evaluations_kind,
                        (te.HostStream(_SURFACE_STEP_BYTES_PER_EDGE * edges),
                         numpy_calls(_SURFACE_NUMPY_CALLS * count)), per_step=True)]
