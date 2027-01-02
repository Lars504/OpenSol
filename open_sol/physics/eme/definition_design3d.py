"""Model features 'design_region' and 'shape_region' of em_eme_3d (the optimization study varies per-column or per-cell
densities, or the parameters of an outline in the zx plane; truncated_adjoint gives the exact gradient): params, apply,
results, validation and estimates; definition3d appends EME_DESIGN_FEATURES_3D."""
import math
from dataclasses import replace

import numpy as np

from ...core import time_estimate as te
from ...core.design_density import design_region_result
from ...core.memory_estimate import (BOOL_BYTES, COMPLEX128_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate,
                                     solver_item)
from ...core.shape_map import shape_region_result
from ...core.solve_method import HeldObject
from ...model.definition_helpers import optimization_evaluations
from ...model.definition_shape import (SHAPE_DESCRIPTION, SHAPE_REGION, SHAPE_SUMMARY, model_reach, shape_outline,
                                       shape_params, validate_shape)
from ...model.geometry import expand_entities
from ...model.schema import OPTIMIZATION_STUDY, FeatureType, Issue, Param, feature_path
from ...model.varied_values import stays_equal
from ..em.definition_common import object_result
from ..em.definition_design import _PARAMS as _PLANAR_DESIGN_PARAMS
from ..em3d.definition_design3d import box_object_cells, design_object_materials
from ..em3d.definition_sources3d import window_axes
from .definition import (_DEFAULT_PERIODS, design_slices, physics_counter, section_tolerance_issues,
                         shared_design_features)
from .eme_solve_methods import MODE_DERIVATIVES_ITEM
from .truncated_adjoint import KRYLOV_BASIS_TYPICAL

DESIGN_REGION = 'design_region'
SHAPE_PLANE = 'zx'               # axis letters of solver3d.DESIGN_PLANE
_EXTRUDED = 'y'                  # the design is constant along it
_BLOCK_COLUMNS = 8               # right-hand sides of a block solve (truncated_adjoint: 4 per section end)
_FILTER_ENTRY_BYTES = 24         # int64 row, int64 column, float64 weight

_FILTER_HELP = ('Radius R of the conic filter rho_tilde_a = sum_b w_ab V_b rho_b / sum_b w_ab V_b, w_ab = max(0, R - '
                '|c_a - c_b|) (V cell volume, c cell centre): smallest feature ~R, no checkerboards; 0 = none. Use >= '
                '2 cells (the longer of the z and x cells); typical 50-150 nm. Host memory 24 B per filter entry: '
                'columns x pi R^2 / (dz dx) entries with extrude_axis y, cells x 4/3 pi R^3 / (dx dy dz) free.')
_DESIGN_PARAMS = tuple(replace(param, help=_FILTER_HELP) if param.name == 'filter_radius' else param
                       for param in _PLANAR_DESIGN_PARAMS) + (
    Param('extrude_axis', 'choice', 'none', label='Same shape along', choices=('none', _EXTRUDED),
          choice_labels=(('none', 'Nothing (free 3D material)'), (_EXTRUDED, 'y (one etched mask, chip in the zx '
                                                                             'plane)')),
          help="'y': one density per grid column along y (the height of a chip whose guides run along z), so the "
               'design is one mask in the zx plane etched straight down; filter_radius is then a radius in '
               "that plane and the gradient sums over each column. Needed for the study's minimum_width / "
               "minimum_gap. 'none': one density per cell.",
          tip='y gives the design the same outline at every height, which one etched mask can make; choose it for a '
              'device on a chip. It is needed for minimum widths.'),)
_DESIGN_DESCRIPTION = (
    'Density design region of em_eme_3d: every window cell of the selected objects (extrude_axis y: every column along '
    'y) has a density rho in [0, 1], filtered (conic) and projected (tanh) to rho_bar, and gets eps = eps_min + '
    'rho_bar (eps_max - eps_min) in eps_xx, eps_yy and eps_r (isotropic), overwriting the material permittivity. Keep '
    'the region off the first and last z cell layer (the ports: the build refuses it), off perfect conductors and '
    'dispersive materials, and off other design regions of the physics; sigma_e of a design cell stays. Every distinct '
    'z layer of the region is its own section: one mode solve per evaluation and, for the gradient, one more '
    'factorisation with some tens of block solves, whatever the number of variables; sections outside the design keep '
    'their modes. The gradient is the exact derivative of the solved scheme for any n_modes (see adjoint_objective). '
    'The optimization study varies rho to maximise the adjoint_objective sum J; other studies solve the '
    'initial_density design. Output fields design_density = rho_bar (0 outside) and eps_sensitivity '
    "(on the z layers of the design). Result 'xy' versus iteration as the 2D design_region: series objective (J, a "
    'power fraction) and grayness; extras '
    'n_cells, eps_min, eps_max, mean_density, final_grayness, fill_fraction (volume-weighted mean rho_bar), '
    'eta_sensitivity, note, with extrude_axis y also n_variables and layout (the mask: first axis z, second x). '
    'export_layout draws the xy plane and does not take this mask.')
_DESIGN_SUMMARY = ('Marks the cells whose material an optimization study may change one by one, between two '
                   "permittivities, to improve the 'Optimization objective' features.")
_SHAPE_3D_NOTE = (
    ' em_eme_3d: the outline lies in the zx plane (corner columns z, x; a body of half widths along z is a taper or '
    'coupler) and every design cell of a column along y takes the same value; the rules on ports, conductors, '
    'dispersive materials and the cost are those of design_region. The z mesh does not move, so a section length may '
    'be varied through the positions of the outline, by its area share of the cut z layers. export_layout does not '
    'take this outline.')


# ---- apply ----
def _object_parts(ctx, feature_spec, selection):
    if selection.is_all:   # refused by _cell_issues
        raise ValueError(f"{feature_spec.type} '{feature_spec.name}' selects 'all': select the design objects")
    return [ctx.object_box_mask(name) for name in selection.objects]


def _apply_design_region(ctx, solver, feature_spec, values, selection):
    return solver.add_design_region(_object_parts(ctx, feature_spec, selection), values['eps_min'], values['eps_max'],
                                    initial_density=values['initial_density'], filter_radius=values['filter_radius'],
                                    projection_beta=values['projection_beta'], projection_eta=values['projection_eta'],
                                    extruded=values['extrude_axis'] == _EXTRUDED)


def _apply_shape_region(ctx, solver, feature_spec, values, selection):
    outline = shape_outline(ctx.spec.parameters, feature_spec.params, values, model_reach(ctx.domain.physical_extent()),
                            SHAPE_PLANE)
    return solver.add_shape_region(_object_parts(ctx, feature_spec, selection), outline, values['eps_min'],
                                   values['eps_max'])


# ---- validation ----
def _cell_issues(vctx, feature_spec, path) -> list:
    """What the cells of a design / shape region must fulfil: drawn objects, no dispersive material, off the port layers
    (box objects; the build checks the drawn cells of every kind)."""
    try:
        names = expand_entities(vctx.spec, feature_spec.selection)
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return []
    if 'all' in names:
        return [Issue('error', path, f"{feature_spec.type} selects 'all': select the design objects")]
    issues = []
    for name, material, properties, dispersion in design_object_materials(vctx, names):
        if dispersion:
            issues.append(Issue('error', path, f"design object '{name}' has the dispersive material '{material.name}': "
                                               'its poles would stay in the design cells; draw it on a material '
                                               'without dispersion'))
        lossy = [f'{key} = {properties[key]}' for key, neutral in (('sigma_e', 0.0), ('mu_r', 1.0), ('sigma_m', 0.0))
                 if isinstance(properties.get(key), (int, float)) and properties[key] != neutral]
        if lossy:
            issues.append(Issue('warning', path, f"design object '{name}' has the material '{material.name}' with "
                                                 f"{', '.join(lossy)}, which every design cell keeps whatever its "
                                                 'density'))
    axes = window_axes(vctx.mesh)
    for name in names if axes is not None else ():
        cells = box_object_cells(vctx, name, axes)
        if cells is not None and (cells[2][0] <= axes[2][1] or cells[2][1] >= axes[2][2]):
            issues.append(Issue('error', path, f"design object '{name}' reaches the first or last cell layer along z: "
                                               'these are the ports, whose modes are held fixed; keep the design at '
                                               'least one cell layer inside'))
    return issues


def _validate_design_region(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if values['eps_min'] == values['eps_max'] and stays_equal(vctx, feature_spec.params, ('eps_min', 'eps_max')):
        issues.append(Issue('warning', path, f"eps_min equals eps_max ({values['eps_min']!r}): the density does not "
                                             'change the permittivity, so there is nothing to optimise'))
    if vctx.study_type != OPTIMIZATION_STUDY:
        issues.append(Issue('info', path, f'design_region keeps its initial_density design in a {vctx.study_type} '
                                          f'study; only an {OPTIMIZATION_STUDY} study changes it'))
    return issues + _cell_issues(vctx, feature_spec, path)


def _validate_shape_region(vctx, physics_spec, feature_spec, values):
    return (validate_shape(vctx, physics_spec, feature_spec, values, SHAPE_PLANE)
            + _cell_issues(vctx, feature_spec, feature_path(physics_spec, feature_spec)))


def optimization_issues(vctx, physics_spec, settings_values, path) -> list:
    """What an optimization study cannot do on em_eme_3d (solver3d._add_design_gradients is the run twin): a section
    tolerance (overridable), a repeated unit cell; info on the truncated basis."""
    if vctx.study_type != OPTIMIZATION_STUDY:
        return []
    issues = section_tolerance_issues(vctx, settings_values, path)
    for feature in physics_spec.features:
        periods = feature.params.get('n_periods', _DEFAULT_PERIODS)   # a formula: the run checks its value
        if feature.enabled and feature.type == 'eme_periodic' and isinstance(periods, int) and periods != 1:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                'the exact design gradient does not run through a repeated unit cell: draw the periods '
                                '(equal cross-sections are solved once) and disable this feature'))
    issues.append(Issue('info', path, f"n_modes {settings_values['n_modes']}: the gradient is exact for this number of "
                                      'modes, but the optimiser may use what the missing modes leave out; solve the '
                                      'finished design again with more modes'))
    return issues


# ---- estimates ----
def _design_memory(values, n_selected_cells, mesh, context):
    """The cell mask on the device, and on the host the filter entries and densities (float64)."""
    cells = max(int(n_selected_cells), 1)
    axes = window_axes(mesh)
    spacings = [float(np.median(np.diff(edges))) for edges, _, _ in axes] if axes else [math.inf] * 3
    radius = float(values['filter_radius'])
    if values['extrude_axis'] == _EXTRUDED:
        reached = math.pi * radius ** 2 / (spacings[0] * spacings[2])
        variables = min(cells, int(mesh.nx) * int(mesh.nz))   # columns: at most every one of the grid
    else:
        reached = 4.0 / 3.0 * math.pi * radius ** 3 / math.prod(spacings)
        variables = cells
    neighbours = min(float(variables), 1.0 + reached)
    return MemoryEstimate.from_items(
        (('design cell mask (bool)', BOOL_BYTES * cells),), build_extra=FLOAT32_BYTES * cells,
        host_items=((f'design filter entries (~{neighbours:.3g} per density, {_FILTER_ENTRY_BYTES} B each)',
                     int(_FILTER_ENTRY_BYTES * variables * neighbours)),
                    ('design densities, gradients and their totals (12 x float64 per cell)',
                     12 * FLOAT64_BYTES * cells)))


def _shape_memory(values, n_selected_cells, mesh, context):
    """As an extruded design_region without a filter."""
    return _design_memory({'filter_radius': 0.0, 'extrude_axis': _EXTRUDED}, n_selected_cells, mesh, context)


def gradient_memory(context, unknowns, n_modes, on_device) -> tuple:
    """((host items), (transient items), method labels) of the exact design gradient (truncated_adjoint, one section at
    a time after the solve, its factor in the place of the mode solve's): the Krylov basis and the mode derivatives,
    on a cuDSS factor its block-solve vectors."""
    if not shared_design_features(context):
        return (), (), []
    host = ((f'design gradient: Krylov basis (~{KRYLOV_BASIS_TYPICAL} vectors) and mode derivatives (complex128)',
             COMPLEX128_BYTES * unknowns * (KRYLOV_BASIS_TYPICAL + 4 * n_modes)),)
    transient = ()
    if on_device:   # right-hand sides, solutions and the refinement residual of one block
        transient = (('design gradient', solver_item('eigen', 'design gradient block-solve vectors (complex128)'),
                      3 * _BLOCK_COLUMNS * COMPLEX128_BYTES * unknowns),)
    return host, transient, [host[0][0], *(HeldObject(label, until='adjoint') for _, label, _ in transient)]


def gradient_time(context, slices, n_modes, unknowns, eigen_work) -> te.TimeEstimate:
    """Per design section and evaluation one factorisation, about KRYLOV_BASIS_TYPICAL solved columns (priced as one
    more mode solve: eigen_work = the TimeEstimate of a single one) and their orthogonalisation."""
    sections = design_slices(context, slices, 'z')
    if not sections:
        return te.TimeEstimate()
    evaluations, _, limit = optimization_evaluations(context)
    ops = [(item.count * op[0], op[1]) if isinstance(op, tuple) else (item.count, op)
           for item in eigen_work.items for op in item.ops]
    ops += [te.DenseFlops(16.0 * unknowns * KRYLOV_BASIS_TYPICAL * (KRYLOV_BASIS_TYPICAL + 2.0 * n_modes), host=True),
            te.PythonCalls(500)]
    return te.TimeEstimate((te.TimeItem(
        MODE_DERIVATIVES_ITEM, 'section', evaluations * sections, 'guess', tuple(ops),
        limit=None if limit is None else limit * sections, counter=physics_counter(context, 'gradient_sections'),
        seconds_counter=physics_counter(context, 'gradient_seconds')),))


EME_DESIGN_FEATURES_3D = (
    FeatureType(DESIGN_REGION, 'Design region', 'domain_condition', 'domain', params=_DESIGN_PARAMS,
                result_kind='xy', description=_DESIGN_DESCRIPTION, summary=_DESIGN_SUMMARY,
                apply=_apply_design_region, result=object_result(design_region_result),
                validate=_validate_design_region, memory_estimate=_design_memory, memory_estimate_context=True),
    FeatureType(SHAPE_REGION, 'Shape region', 'domain_condition', 'domain', params=shape_params(SHAPE_PLANE),
                result_kind='xy', description=SHAPE_DESCRIPTION + _SHAPE_3D_NOTE, summary=SHAPE_SUMMARY,
                apply=_apply_shape_region, result=object_result(shape_region_result), validate=_validate_shape_region,
                memory_estimate=_shape_memory, memory_estimate_context=True),
)
