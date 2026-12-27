"""Model definitions of the features bloch_bands (bands along a path of Bloch vectors from a few full eigen solves,
bloch_bands.BandDiagram, solved by the eigenfrequency study: solver_hooks.DispersionSweepSolver) and bloch_band_curves
(their plot) of em_fdfd_ez, em_fdfd_hz and em_fdfd_3d on tensor meshes, and the size and run time of a planned sweep.
Also its steps in the solve flow (band_sweep_steps)."""
import math
from dataclasses import dataclass, replace

from ...core import time_estimate as te
from ...core.constants import TENSOR_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES
from ...core.solve_method import HeldObject, MethodStep
from ...model.definition_helpers import DISPERSION_SWEEP_FEATURES
from ...model.schema import EIGENFREQUENCY_STUDY, FeatureType, Issue, Param, feature_path, resolve_values
from ...solvers.arpack_shift_invert import APPLICATIONS_ITEM, FACTORISATIONS_ITEM, PLAN_ITEM
from ...solvers.bloch_basis import STATIC_FRACTION
from .bloch_bands import (GENERAL_TOLERANCE, HERMITIAN_TOLERANCE, MIN_EXTRA_MODES, MIN_WRAP_CELLS, PHASE_SNAP,
                          BandCurves, BandDiagram, default_extra_modes)
from .definition_common import with_low_search
from .eigenfrequency import FILTER_ITEM, LOW_SEARCH_SUFFIX, REGION_COLUMN, resonance_filter_time_item

BLOCH_BANDS = DISPERSION_SWEEP_FEATURES[0]   # 'bloch_bands' (the solve flow lists its step by it)
BLOCH_BAND_CURVES = 'bloch_band_curves'
SWEEP_SUFFIX = ' (band sweep)'   # of the run-time items, apart from those of the resonance solve
REDUCED_ITEM = 'reduced band problems'

_CURVES_PARAMS = (
    Param('bands', 'str', '', label='Band diagram feature',
          help=f'Name of the {BLOCH_BANDS} feature of this physics whose bands are drawn; empty: the only one.',
          tip='Which band diagram to draw; leave empty when the physics has only one.'),
)


# ---- parameters ----
def bloch_band_params(dimensions) -> tuple:
    """Params of bloch_bands in a model of 2 or 3 dimensions (one path column per axis)."""
    axes = 'xyz'[:dimensions]
    start, stop = (0.0,) * dimensions, (0.5,) + (0.0,) * (dimensions - 1)
    corner_example = '0, 0\n0.5, 0\n0.5, 0.5\n0, 0' if dimensions == 2 else '0, 0, 0\n0.5, 0, 0\n0.5, 0.5, 0\n0, 0, 0'
    return (
        Param('path', 'table', (start, stop), label='Path corners', columns=tuple((f'k{axis}', '1') for axis in axes),
              help='Corners of the path of Bloch vectors, one row each, in units of 2 pi / period of every axis '
                   '(meshed period; F(r + L) = F(r) exp(-j k L)): 0 is the zone centre, 0.5 the zone edge. The path '
                   'runs straight from row to row; one row alone is a single Bloch vector. An axis without periodic '
                   f'faces takes 0; k can change only along an axis of at least {MIN_WRAP_CELLS} cells. A path that '
                   'returns to its first corner solves it once. The bloch_k settings play no part here.',
              tip='The path through the phase steps between neighbouring cells, one corner per line and one number per '
                  'axis: 0 is no phase step, 0.5 half a cycle (the largest distinct one). Use 0 for an axis that is '
                  f'not periodic.\n\nExample:\n{corner_example}'),
        Param('points_per_segment', 'int', 10, label='Points per segment', min=1, max=1000,
              help='Bloch vectors on each straight part of the path, evenly spaced, its end corner included (the first '
                   'corner of the path is one more). More points are cheap: most are not solved fully. They also show '
                   'narrow crossings better.',
              tip='How many points to compute between two corners. More points give smoother curves and cost little.'),
        Param('n_bands', 'int', 6, label='Number of bands', min=1, max=200,
              help='Bands listed at every Bloch vector: those nearest the target wavelength of the physics in omega^2, '
                   'sorted by frequency. For the lowest bands set a long target wavelength. A full solve that finds '
                   'fewer stops the run with an error.',
              tip='How many bands to list at each point, starting with those closest to the target wavelength of the '
                  'physics.'),
        Param('tolerance', 'float', None, label='Tolerance', unit='1', min=0.0, min_exclusive=True, max=0.05,
              optional=True,
              help='Largest relative residual ||L u - lambda M u|| / (|lambda| ||M u||) of a band, lambda = (omega / '
                   f'c0)^2. Empty: {HERMITIAN_TOLERANCE:g} without loss and absorbing layers (the error of omega is '
                   f'then of second order in it, about 1e-8 to 1e-6), else {GENERAL_TOLERANCE:g} (first order). '
                   'Smaller: more full solves.',
              tip='How exactly every band must fulfil the wave equation. Leave empty for a value that suits the '
                  'model.'),
        Param('extra_modes', 'int', None, label='Extra modes per full solve', min=0, max=200, optional=True,
              help='Advanced. Modes that a full solve finds beyond the bands asked for. They guard against a band that '
                   'enters the list between two full solves, and make the small problems better. Empty: half of '
                   f'n_bands, at least {MIN_EXTRA_MODES}.',
              tip='Advanced: more modes than asked for make each full solve slower, but fewer of them are needed and '
                  'no band is overlooked. Leave empty for the default.'),
        Param('max_full_solves', 'int', None, label='Most full solves', min=2, optional=True,
              help='Advanced. Limit of the full eigen solves; bands above the tolerance are then listed with their '
                   'residual, with a warning. Empty: as many as the tolerance needs (at most one per Bloch vector).',
              tip='Advanced: upper limit on the number of full solves, for a quick look. Leave empty for as many as '
                  'the accuracy needs.'),
    )


# ---- apply, results ----
def _apply_bands(ctx, solver, feature_spec, values, selection):
    diagram = BandDiagram(feature_spec.name, values['path'], values['points_per_segment'], values['n_bands'],
                          values['tolerance'], values['extra_modes'], values['max_full_solves'])
    solver.dispersion_sweeps.append(diagram)   # solved by the eigenfrequency study (DispersionSweepSolver)
    return diagram


def _bands_result(session, solver, diagram, feature_spec, options):
    return diagram.table(solver)


def _apply_curves(ctx, solver, feature_spec, values, selection):
    return BandCurves(feature_spec.name, values['bands'])


def _curves_result(session, solver, curves, feature_spec, options):
    return curves.curves(solver)


# ---- validation (CPU only) ----
def _validate_bands(vctx, physics_spec, feature_spec, values):
    """Warning when no eigenfrequency study solves the physics; errors for a polar grid, a model without periodic faces,
    a path that changes k along an axis without them or with too few cells, and equal corners in a row."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if vctx.study_type != EIGENFREQUENCY_STUDY or not vctx.spec.study.solves(physics_spec.name):
        issues.append(Issue('warning', path, f'{BLOCH_BANDS} is solved only by an {EIGENFREQUENCY_STUDY} study that '
                                             'solves this physics: its result will be missing'))
    if vctx.domain_map is not None and vctx.domain_map.mapped:
        return issues + [Issue('error', path, f'{BLOCH_BANDS} needs a Cartesian grid: a Bloch wave repeats along '
                                              'straight axes')]
    try:
        settings = resolve_values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings,
                                  vctx.parameters)
    except (KeyError, ValueError, TypeError):   # reported at the physics
        return issues
    corners = values['path']
    axes = 'xyz'[:len(corners[0])]
    periodic = [axis for axis in axes if settings[f'bc_{axis}_lo'] == settings[f'bc_{axis}_hi'] == 'periodic']
    if not periodic:
        return issues + [Issue('error', path, f'{BLOCH_BANDS} needs a periodic cell: set both faces of at least one '
                                              "axis to 'periodic' (bc_x_lo and bc_x_hi, ...)")]
    for index, axis in enumerate(axes):
        components = [corner[index] for corner in corners]
        if axis not in periodic:
            if any(component != 0.0 for component in components):
                issues.append(Issue('error', path, f'the path has k{axis} != 0, but the {axis} faces are not periodic: '
                                                   f'set k{axis} to 0 or both {axis} faces to periodic'))
            continue
        edges = None if vctx.mesh is None or vctx.mesh.kind != TENSOR_MESH else vctx.mesh.window_edges(axis)
        if edges is None or len(edges) - 1 >= MIN_WRAP_CELLS:
            continue
        solved = settings[f'bloch_k{axis}'] * float(edges[-1] - edges[0]) / (2.0 * math.pi)
        if any(abs(component - solved) > PHASE_SNAP / (2.0 * math.pi) for component in components):
            issues.append(Issue('error', path, f'the mesh has {len(edges) - 1} cell(s) along {axis}, and k{axis} can '
                                               f'differ from the bloch_k{axis} of the physics ({solved:.6g} in units '
                                               f'of 2 pi / period) only with at least {MIN_WRAP_CELLS}: refine the '
                                               f'mesh along {axis} or set k{axis} to that value'))
    if any(tuple(start) == tuple(stop) for start, stop in zip(corners[:-1], corners[1:])):
        issues.append(Issue('error', path, 'two corners of the path that follow each other are equal: remove one'))
    return issues


def _validate_curves(vctx, physics_spec, feature_spec, values):
    """Error when the bloch_bands feature to draw is missing or ambiguous."""
    name = values['bands']
    count = sum(1 for feature in physics_spec.features
                if feature.enabled and feature.type == BLOCH_BANDS and name in ('', feature.name))
    if count == 1:
        return []
    text = (f"no enabled {BLOCH_BANDS} feature named '{name}'" if name
            else f'{count} enabled {BLOCH_BANDS} features: name one in bands' if count
            else f'no enabled {BLOCH_BANDS} feature: add one')
    return [Issue('error', feature_path(physics_spec, feature_spec), f'{BLOCH_BAND_CURVES}: the physics has {text}')]


# ---- estimates ----
@dataclass(frozen=True)
class PlannedSweep:
    """Sizes of one bloch_bands feature before the run: Bloch vectors, bands, modes per full solve, and the full solves
    (a guess: bloch_bands.full_solves_guess) with their limit."""
    n_points: int
    n_bands: int
    modes: int
    full_solves: int
    limit: int


def planned_band_sweeps(context) -> list:
    """[PlannedSweep] of the enabled bloch_bands features that the study solves (MemoryContext or TimeContext)."""
    study, physics_spec = context.spec.study, context.physics_spec
    if study.type != EIGENFREQUENCY_STUDY or not study.solves(physics_spec.name):
        return []
    sweeps = []
    for feature in physics_spec.features:
        if not feature.enabled or feature.type != BLOCH_BANDS:
            continue
        try:
            values = resolve_values(bloch_band_params(context.spec.dimensions), feature.params, context.parameters)
            diagram = BandDiagram(feature.name, values['path'], values['points_per_segment'], values['n_bands'],
                                  max_full_solves=values['max_full_solves'])
        except (KeyError, ValueError, TypeError):   # reported by validate
            continue
        extra = default_extra_modes(diagram.n_bands) if values['extra_modes'] is None else values['extra_modes']
        limit = min(diagram.n_points, values['max_full_solves'] or diagram.n_points)
        sweeps.append(PlannedSweep(diagram.n_points, diagram.n_bands, diagram.n_bands + int(extra),
                                   diagram.guessed_solves, limit))
    return sweeps


def with_band_sweeps(context, estimate, *, unknowns, nnz, basis_per_wanted=0, modes_below=None, **work):
    """estimate (the resonance solve of an em_fdfd type) + its planned band sweeps: per full solve one LU and one
    unpolished search of the 'eigen' role for 2 modes + 10 eigenpairs (work: its further SolverWork fields; modes_below:
    a squared-Cayley search with its second one, definition_common.with_low_search), and the
    reduced problems on the host, one per Bloch vector and full solve. The count counters of the eigen role add up over
    both kinds of solve, so no item is compared with them; their seconds are."""
    sweeps = planned_band_sweeps(context)
    if not sweeps:
        return estimate
    parts = [replace(estimate, items=tuple(replace(item, counter=()) if item.role == 'eigen' else item
                                           for item in estimate.items))]
    for sweep in sweeps:
        solves, eigenpairs = float(sweep.full_solves), 2 * sweep.modes + 10

        def full_solves(wanted, solves=solves, limit=sweep.limit):
            search = context.solver_work('eigen', unknowns=unknowns, nnz=nnz, value_bytes=COMPLEX128_BYTES,
                                         solves=solves, solves_kind='guess', factorizations=solves,
                                         factorizations_kind='guess', eigenpairs=wanted,
                                         default_basis=basis_per_wanted * wanted, **work)
            per_solve = resonance_filter_time_item(context.backend, unknowns, nnz, wanted)
            return replace(search, items=(*search.items, replace(per_solve, count=solves * per_solve.count,
                                                                 limit=limit * per_solve.limit)))
        search = (full_solves(eigenpairs) if modes_below is None else
                  with_low_search(full_solves, eigenpairs, modes_below, solves, sweep.limit))
        items = list(search.items)
        if sweep.n_points > 1:   # per evaluation: L on the new modes and on the bands, both in a half-grown basis
            columns, basis = sweep.modes + sweep.n_bands, 0.5 * sweep.modes * solves
            ops = (te.HostStream(COMPLEX128_CSR_ENTRY_BYTES * nnz
                                 + COMPLEX128_BYTES * columns * (nnz + 6.0 * unknowns)),
                   te.DenseFlops(8.0 * unknowns * basis * columns, host=True), te.PythonCalls(20))
            items.append(te.TimeItem(REDUCED_ITEM, 'reduced problem', (sweep.n_points - 1) * solves, 'guess', ops,
                                     limit=float((sweep.n_points - 1) * sweep.limit)))
        parts.append(replace(search, items=tuple(replace(item, label=item.label + SWEEP_SUFFIX, counter=())
                                                 for item in items)))
    return te.combine(parts)


# ---- solve method (core.solve_method; equations: headers of bloch_bands and solvers.bloch_basis) ----
def band_sweep_steps(sweeps, unknowns, library, *, operator, solve, modes, again) -> tuple:
    """MethodSteps of the PlannedSweeps `sweeps` (at least one) after those of the resonance solve: unknowns of the
    operator, library = the eigen role's factorisation in words, and the labels of the memory items of the pencil
    (operator), of a full solve (solve: freed after it), of the modes kept from all of them (modes) and of the
    resonance solve whose memory a full solve takes again."""
    n_points, n_solves = sum(sweep.n_points for sweep in sweeps), sum(sweep.full_solves for sweep in sweeps)
    largest = max(sweeps, key=lambda sweep: sweep.modes * sweep.full_solves)
    eigenvalue = (r'\lambda', '(omega / c_0)^2 of a band, omega its complex angular frequency')
    matrices = (r'K, M', 'the derivative part and the material part of the matrix')
    solved = (r'\mathbf{k}_{i}, \mathbf{u}_{i,n}', 'a fully solved point of the path and its modes, n = 1 .. m')
    weights = ('D', 'the cell volumes in a model without loss and absorbing layers (they make the problem symmetric), '
                    'else 1')
    steps = [
        MethodStep(
            'sweep_matrix', 'Band diagram: set the matrix to a point of the path (Bloch phase)',
            'From one period to the next the wave repeats with a phase, which the point of the path sets. It enters '
            'only the few matrix entries that join opposite ends of the periodic cell, so a copy of the matrix above '
            'serves every point. The material values and absorbing layers stay those at the target wavelength.',
            terms=('bloch', 'eigenvector'), creates=tuple(operator),
            equation=r'K(\mathbf{k}) \, \mathbf{u} &= \lambda M \mathbf{u}, \qquad \lambda = \left( '
                     r'\frac{\omega}{c_{0}} \right)^{2} \\ K_{pq}(\mathbf{k}) &= K_{pq}(0) \, '
                     r'e^{-j \sum_{a} w_{a} k_{a} L_{a}}',
            symbols=((r'\mathbf{k}', 'wave vector of the point (Bloch vector), with the component k_a along axis a'),
                     (r'\mathbf{u}', 'the field of a band at that point'), eigenvalue, matrices,
                     (r'L_{a}', 'period of the cell along axis a'),
                     (r'w_{a}', '+1 where the entry of row p and column q reaches over the upper end of the cell, -1 '
                                'over the lower end, 0 inside'))),
        MethodStep(
            'sweep_solves', f'Band diagram: full solves at a few points (LU, {library})',
            f'Both ends of the path are solved completely, and every point that the check below asks for: about '
            f'{n_solves} of {n_points} points (a guess: the run decides). Each is one more factorisation and search as '
            f'above, for the {largest.modes} modes nearest the target. All these modes are kept.',
            role='eigen', terms=('lu', 'shift_invert'),
            creates=(*(HeldObject(label, until='sweep_solves') for label in solve), *modes), again=tuple(again),
            work=(FACTORISATIONS_ITEM + SWEEP_SUFFIX, APPLICATIONS_ITEM + SWEEP_SUFFIX, FILTER_ITEM + SWEEP_SUFFIX),
            also_work=(PLAN_ITEM + SWEEP_SUFFIX, *(item + LOW_SEARCH_SUFFIX + SWEEP_SUFFIX for item in (
                FACTORISATIONS_ITEM, APPLICATIONS_ITEM, FILTER_ITEM, PLAN_ITEM))),
            equation=r'K(\mathbf{k}_{i}) - \sigma M &= L U \\ K(\mathbf{k}_{i}) \, \mathbf{u}_{i,n} &= '
                     r'\lambda_{i,n} M \mathbf{u}_{i,n}, \qquad n = 1, \ldots, m',
            symbols=(solved, (r'L, U', 'lower and upper triangular factors'),
                     (r'\sigma', 'the shift, just off the target (see what is searched)'),
                     (r'm', 'the bands asked for and the extra modes'), eigenvalue, matrices),
            diagram='factorisation:kind=lu')]
    if any(sweep.n_points > 1 for sweep in sweeps):
        steps += [
            MethodStep(
                'sweep_reduced', 'Band diagram: a small problem at every other point (reduced Bloch mode expansion)',
                'The kept modes are moved to the point by their Bloch phase, and each band there is taken as a mix of '
                f'them. That leaves a small, full matrix of about {largest.modes * largest.full_solves} rows instead '
                f'of {int(unknowns):,}, with no factorisation of the large one.',
                terms=('bloch_mode_expansion',), work=(REDUCED_ITEM + SWEEP_SUFFIX,),
                equation=r'\mathbf{u} &\approx V \mathbf{y}, \qquad V = \left[ e^{-j (\mathbf{k} - \mathbf{k}_{i}) '
                         r'\cdot \mathbf{r}} \, \mathbf{u}_{i,n} \right] \\ V^{H} D K(\mathbf{k}) V \, \mathbf{y} '
                         r'&= \lambda \, V^{H} D M V \, \mathbf{y}',
                symbols=((r'V', 'the kept modes at this point, one column each (made orthogonal to each other); V^H: '
                                'its conjugate transpose'),
                         (r'\mathbf{y}', 'how much of each mode the band takes'),
                         (r'\mathbf{r}', 'position of each unknown'), solved, eigenvalue, weights)),
            MethodStep(
                'sweep_check', 'Band diagram: check every band',
                'Each band is put back into the full equation at its point. Where one misses the tolerance, the point '
                'with the largest error is solved completely too, and all other points are repeated with the longer '
                'list of modes (up to the most full solves that the feature allows). Mixes with a large '
                'error that share next to nothing with a solved mode are no bands and are left out.',
                equation=r'\frac{| D \left( K(\mathbf{k}) \, \mathbf{u} - \lambda M \mathbf{u} \right) |}{| \lambda '
                         r'| \, | D M \mathbf{u} |} \le \tau',
                symbols=((r'\tau', f'the tolerance of the feature; left empty {HERMITIAN_TOLERANCE:g} without loss and '
                                   f'absorbing layers, else {GENERAL_TOLERANCE:g}'),
                         (r'| \lambda |', f'taken as at least {STATIC_FRACTION:g} of the largest one found, for bands '
                                          'near zero frequency'), weights))]
    return tuple(steps)


# ---- feature types ----
def bloch_band_features(dimensions) -> tuple:
    """The bloch_bands and bloch_band_curves FeatureTypes of an em_fdfd type of 2 or 3 dimensions."""
    components = ', '.join(f'k{axis}' for axis in 'xyz'[:dimensions])
    zone_centre = ('At the zone centre the uniform static field (omega = 0) is the end of the lowest band; its '
                   'wavelength and Q are nan.' if dimensions == 2 else
                   'At the zone centre the bands that end at omega = 0 are left out (they cannot be told from static '
                   'fields); the next higher ones are listed instead, with a warning.')
    extras = ('n_points, n_full_solves, n_unconverged (Bloch vectors with a band above the tolerance), '
              'full_solve_seconds, reduced_seconds, basis_size, tolerance, corner_points (numbers of the Bloch vectors '
              'at the corners), target_wavelength, warnings')
    bands = FeatureType(
        BLOCH_BANDS, 'Band diagram (few full solves)', 'monitor', None, params=bloch_band_params(dimensions),
        result_kind='table',
        summary='Computes the bands of a periodic cell along a path of phase steps in one run: only a few points are '
                'solved fully, the others follow from their fields, and every band is checked.',
        description=(
            f'Bands of a periodic cell at many Bloch vectors ({components}) along a path, solved by an '
            f'{EIGENFREQUENCY_STUDY} study after its resonance snapshots (which stay as they are). Both ends of the '
            'path get a full eigen solve (the eigen role); at every other Bloch vector the problem is projected onto '
            'the modes of all full solves, moved there by their Bloch phase (reduced Bloch mode expansion), and the '
            'relative residual of every band is computed. While one exceeds the tolerance, the Bloch vector of the '
            'largest residual gets a full solve too. The operator is assembled once, at the target '
            'wavelength: dispersion and the PML stretch are frozen there, as for the resonances. Instead of a sweep of '
            "bloch_k with one build per value. Result 'table', one row per Bloch vector and band: point (number of the "
            'Bloch vector from 0, as in the warnings), path_length '
            f'[rad/m] from the first corner, {components} [rad/m] as solved, band (1 = the lowest listed), frequency = '
            'Re(omega) / (2 pi) and frequency_imag [Hz] (> 0 decays), wavelength [m], q_factor (inf: lossless), '
            'pml_fraction, residual (relative, of omega^2), full_solve (1 = solved fully), with a region of '
            f'resonance_table also {REGION_COLUMN[0]}. Extras {extras}. The bands listed are the n_bands nearest the '
            'target at each Bloch vector, so a band number is no fixed band: where a band leaves the list at one end '
            'and another enters at the other end, the numbers shift. A long target wavelength lists the lowest bands, '
            f'whose numbers stay. {zone_centre} A band that neither neighbouring full solve found can be missed '
            'without a sign: extra_modes guards against it. A full solve drops modes in the PML or outside a resonance '
            'region, the reduced ones follow them on (pml_fraction; a warning). Memory: the modes of all full solves '
            f'wait on the host. The plot is the feature {BLOCH_BAND_CURVES}.'),
        apply=_apply_bands, result=_bands_result, validate=_validate_bands)
    curves = FeatureType(
        BLOCH_BAND_CURVES, 'Band diagram plot', 'monitor', None, params=_CURVES_PARAMS, result_kind='xy',
        summary="Draws the frequencies of a 'Band diagram (few full solves)' feature along its path.",
        description=(
            f"Frequency curves of a {BLOCH_BANDS} feature (no solve of its own). Result 'xy' versus the path length "
            'from the first corner [rad/m], one series band_<n> [Hz] per band number (Re(omega) / (2 pi); nan where a '
            f'band was not found). Extras corner_lengths (path length of every corner) and those of {BLOCH_BANDS}: '
            f'{extras}. A curve jumps where the band numbers shift (see {BLOCH_BANDS}).'),
        apply=_apply_curves, result=_curves_result, validate=_validate_curves)
    return bands, curves
