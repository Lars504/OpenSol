"""CPU self-tests of the mesh spec: the S7.1 tensor-grid options (anisotropic refinements, coordinate bands, per-axis
max_ratio, custom edges / segment profiles (2D and z), outer grading) and the S7.2 / S7.5 / S7.7 spec (named meshes per
physics, their validation, the triangle size estimate, adaptation); mesh estimates and validation, plus builtin-mesher
triangle meshes for the element-count estimate and the refusals judged on the built mesh."""
import math
from dataclasses import replace

import numpy as np

from ..core.constants import TENSOR_MESH, TRIANGLE_MESH
from .schema import STATIONARY_STUDY, THERMAL_NOISE_STUDY, SelfTestCase
from .selftest_helpers import SubChecks
from .spec import (AdaptationSpec, AnalyticCurveSpec, CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec,
                   GeometrySpec, MaterialSpec, MeshAxisSpec, MeshBandSpec, MeshBoundaryLayerSpec, MeshSegmentSpec,
                   MeshSpec, ModelSpec, ParameterSpec, PhysicsSpec, RefinementSpec, SolverDefaultsSpec, SolverSpec,
                   StudySpec, SweepSpec)

_SIZE = (10e-6, 4e-6)                # m
_BASE, _FINE, _BAND = 100e-9, 20e-9, 25e-9   # m
_RATIO, _BAND_RATIO = 1.15, 1.3
_RATIO_SLACK = 1.05                  # snap-node taper (core sub file) and float32 widths
_RESCALE_SLACK = 1.02                # an unsnapped axis is rescaled by up to half a base cell over its length
_OUTER = dict(size=1e-3, base=1e-6, fine=0.2e-6, outer_dx=100e-6, ratio=1.3)   # m / 1


def _spec(mesh, size=_SIZE, size_z=None, geometry=()):
    spec = ModelSpec(title='Self-test: S7.1 mesh options', domain=DomainSpec(size_x=size[0], size_y=size[1],
                                                                              size_z=size_z))
    spec.geometry = list(geometry)
    spec.mesh = mesh
    return spec


def _ratio(widths):
    ratios = widths[1:] / widths[:-1]
    return float(np.max(np.maximum(ratios, 1.0 / ratios))) if ratios.size else 1.0


def _check_mesh_options(results_by_name):
    """Every sub-check pass / fail; error = number of failed sub-checks, tolerance 0."""
    from ..core.mesh import segment_widths
    from .meshing import estimate_mesh, line_block_hint
    from .schema import get_registry
    from .validate import validate

    registry = get_registry()
    checks = SubChecks()
    add = checks.add

    waveguide = GeometrySpec('wg', 'rectangle', {'x0': 0.0, 'y0': 1.8e-6, 'x1': _SIZE[0], 'y1': 2.2e-6})
    aniso = _spec(MeshSpec(mode='nonuniform', dx=_BASE, max_ratio=_RATIO,
                           refinements=[RefinementSpec('wg', _FINE, 0.0, dx_x=_BASE)]), geometry=[waveguide])
    mesh = estimate_mesh(aniso, {}, registry)
    add('anisotropic_x_untouched', mesh.nx == round(_SIZE[0] / _BASE) and _ratio(mesh.dx_cells) < 1.0 + 1e-6,
        {'nx': mesh.nx})
    inside = mesh.dy_cells[(mesh.y_edges[:-1] >= 1.8e-6 - 1e-12) & (mesh.y_edges[1:] <= 2.2e-6 + 1e-12)]
    add('anisotropic_y_fine', inside.size == round(0.4e-6 / _FINE)
        and float(np.max(np.abs(inside / _FINE - 1.0))) < 1e-3, int(inside.size))
    add('line_block_hint', set(mesh.line_blocks) == {'x', 'y'} and 'cheaper' in line_block_hint(mesh),
        {axis: list(value) for axis, value in mesh.line_blocks.items()})

    band = _spec(MeshSpec(mode='nonuniform', dx=_BASE, max_ratio=_RATIO, axes=[
        MeshAxisSpec('x', max_ratio=_BAND_RATIO, bands=[MeshBandSpec(4e-6, 5e-6, _BAND)])]))
    mesh = estimate_mesh(band, {}, registry)
    in_band = mesh.dx_cells[(mesh.x_edges[:-1] >= 4e-6 + _BAND) & (mesh.x_edges[1:] <= 5e-6 - _BAND)]
    add('band_fine_inside', in_band.size > 0 and float(np.max(in_band)) <= _BAND * _RESCALE_SLACK, int(in_band.size))
    add('band_axis_ratio', _BAND_RATIO < _ratio(mesh.dx_cells) * 1.2 and _ratio(mesh.dx_cells)
        <= _RATIO_SLACK * _BAND_RATIO, _ratio(mesh.dx_cells))
    add('band_y_uniform', mesh.ny == round(_SIZE[1] / _BASE), mesh.ny)

    segments = [MeshSegmentSpec(20, 1e-6, 'geometric', 0.2), MeshSegmentSpec(40, 3e-6, 'tanh', 5.0),
                MeshSegmentSpec(20, None, 'geometric', 5.0)]
    custom = _spec(MeshSpec(mode='nonuniform', dx=_BASE, axes=[
        MeshAxisSpec('y', segments=segments), MeshAxisSpec('x', edges=[1e-6 * k for k in range(1, 10)])]))
    mesh = estimate_mesh(custom, {}, registry)
    dy, y_edges = mesh.dy_cells, mesh.y_edges
    add('segments_cells_and_ends', mesh.ny == 80 and abs(y_edges[20] - 1e-6) < 1e-12
        and abs(y_edges[60] - 3e-6) < 1e-12 and abs(y_edges[-1] - _SIZE[1]) < 1e-12, mesh.ny)
    add('geometric_ratio', abs(dy[19] / dy[0] - 0.2) < 1e-4 and abs(dy[79] / dy[60] - 5.0) < 1e-4,
        [float(dy[19] / dy[0]), float(dy[79] / dy[60])])
    tanh_piece = dy[20:60]
    add('tanh_ratio', abs(float(tanh_piece.max() / tanh_piece.min()) - 5.0) < 1e-3 and tanh_piece[0] < tanh_piece[20],
        float(tanh_piece.max() / tanh_piece.min()))
    add('custom_edges_completed', mesh.nx == 10 and _ratio(mesh.dx_cells) < 1.0 + 1e-6
        and set(mesh.custom_axes) == {'x', 'y'}, {'nx': mesh.nx, 'custom_axes': list(mesh.custom_axes)})
    widths = segment_widths(1.0, 31, 'tanh', 8.0)
    add('segment_widths_tanh', abs(widths.sum() - 1.0) < 1e-12 and abs(widths.max() / widths.min() - 8.0) < 1e-6
        and abs(widths[0] - widths[-1]) < 1e-12, float(widths.max() / widths.min()))

    size, base = _OUTER['size'], _OUTER['base']
    dot = GeometrySpec('dot', 'rectangle', {'x0': 0.5 * size - 1e-6, 'y0': 0.5 * size - 1e-6, 'x1': 0.5 * size + 1e-6,
                                            'y1': 0.5 * size + 1e-6})
    outer = _spec(MeshSpec(mode='nonuniform', dx=base, max_ratio=_RATIO, outer_dx=_OUTER['outer_dx'],
                           outer_ratio=_OUTER['ratio'], refinements=[RefinementSpec('dot', _OUTER['fine'])]),
                  size=(size, size), geometry=[dot])
    mesh = estimate_mesh(outer, {}, registry)
    dx_max = float(mesh.dx_cells.max())   # the end-cell rescale may stretch the outermost cells by ~10 %
    add('outer_grading_cells', mesh.nx < 0.2 * size / base and 0.5 * _OUTER['outer_dx'] < dx_max
        <= 1.25 * _OUTER['outer_dx'], {'nx': mesh.nx, 'dx_max': dx_max})
    add('outer_grading_ratio', _ratio(mesh.dx_cells) <= _RATIO_SLACK * _OUTER['ratio'], _ratio(mesh.dx_cells))

    stack = _spec(MeshSpec(mode='nonuniform', dx=_BASE, axes=[
        MeshAxisSpec('z', segments=[MeshSegmentSpec(12, None, 'tanh', 3.0)])]), size=(1e-6, 1e-6), size_z=1e-6)
    mesh = estimate_mesh(stack, {}, registry)
    add('custom_z_segments', mesh.nz == 12 and abs(float(mesh.dz_cells.sum()) - 1e-6) < 1e-12
        and abs(float(mesh.dz_cells.max() / mesh.dz_cells.min()) - 3.0) < 1e-3, mesh.nz)

    data = custom.to_dict()
    add('spec_round_trip', ModelSpec.from_dict(data).to_dict() == data)
    flat_z = _spec(MeshSpec(mode='nonuniform', dx=_BASE, axes=[MeshAxisSpec('z', edges=[1e-7])]))
    z_errors = [issue.message for issue in validate(flat_z, registry)
                if issue.level == 'error' and 'needs a 3D model' in issue.message]
    add('z_axis_rejected_in_2d', bool(z_errors), z_errors)

    return checks.result()


_MESH_FINE_DX, _MESH_COARSE_DX = 100e-9, 200e-9   # m: the two uniform meshes of the per-physics checks
_TRIANGLE_H = 250e-9                     # m: maximum element size of the triangle estimate checks


def _meshes_spec(physics, meshes, couplings=(), geometry=()):
    """2D 10 x 4 um model with the given physics, meshes and couplings."""
    spec = ModelSpec(title='Self-test: per-physics meshes', domain=DomainSpec(size_x=_SIZE[0], size_y=_SIZE[1]))
    spec.meshes, spec.physics = list(meshes), list(physics)
    spec.couplings, spec.geometry = list(couplings), list(geometry)
    return spec


def _messages(issues, level, path, text):
    """Messages of the issues at path of the level that contain text."""
    return [issue.message for issue in issues if issue.level == level and issue.path == path and text in issue.message]


def _check_per_physics_spec(results_by_name):
    """Every sub-check pass / fail; error = number of failed sub-checks, tolerance 0."""
    from .. import api
    from ..physics.mechanics.definition import _fem_solid_counts
    from .meshing import (TRIANGLE_FILL, built_mesh_estimates, element_mesh, estimate_memory, estimate_mesh,
                          estimate_meshes, triangle_sizing)
    from .schema import get_registry, solver_grid
    from .validate import validate

    registry = get_registry()
    checks = SubChecks()
    add = checks.add

    one = _meshes_spec([PhysicsSpec('heat', 'heat')], [MeshSpec(mode='uniform', dx=_MESH_FINE_DX)])
    data = one.to_dict()
    data['mesh'] = data.pop('meshes')[0]
    loaded = ModelSpec.from_dict(data)
    add('legacy_mesh_key', loaded.to_dict() == one.to_dict() and len(loaded.meshes) == 1)
    try:
        ModelSpec.from_dict(dict(data, meshes=[data['mesh']]))
        add('legacy_and_meshes_rejected', False)
    except ValueError as exc:
        add('legacy_and_meshes_rejected', True, str(exc))
    checks.add_raises('dict_for_a_spec_rejected', lambda: ModelSpec(solver_defaults={'backend': 'cpu'}), TypeError)
    extended = one.copy()
    extended.physics.append({'name': 'other', 'type': 'heat'})
    checks.add_raises('appended_dict_rejected', lambda: api.check(extended), TypeError)

    split = _meshes_spec([PhysicsSpec('heat', 'heat', mesh='fine'), PhysicsSpec('currents', 'electric_currents',
                                                                                 mesh='coarse')],
                         [MeshSpec('fine', mode='uniform', dx=_MESH_FINE_DX),
                          MeshSpec('coarse', mode='uniform', dx=_MESH_COARSE_DX)])
    meshes = estimate_meshes(split, {}, registry)
    cells = {name: mesh.n_cells for name, mesh in meshes.items()}
    add('per_mesh_estimates', cells == {
        'fine': round(_SIZE[0] / _MESH_FINE_DX) * round(_SIZE[1] / _MESH_FINE_DX),
        'coarse': round(_SIZE[0] / _MESH_COARSE_DX) * round(_SIZE[1] / _MESH_COARSE_DX)}, cells)
    by_mesh = {}
    total = estimate_memory(split, {}, registry, meshes, by_mesh=by_mesh)
    add('memory_sum_of_parts', set(by_mesh) == {'fine', 'coarse'}
        and total.gpu_steady == sum(part.gpu_steady for part in by_mesh.values()),
        {'total': total.gpu_steady, 'parts': {name: part.gpu_steady for name, part in by_mesh.items()}})
    heat_alone = _meshes_spec([PhysicsSpec('heat', 'heat')], [MeshSpec('fine', mode='uniform', dx=_MESH_FINE_DX)])
    alone = estimate_memory(heat_alone, {}, registry)
    add('mesh_part_equals_alone', alone.gpu_steady == by_mesh['fine'].gpu_steady,
        [alone.gpu_steady, by_mesh['fine'].gpu_steady])
    issues = validate(split, registry)
    add('several_meshes_allowed', not _messages(issues, 'error', ('meshes',), ''),
        _messages(issues, 'error', ('meshes',), ''))

    em_split = _meshes_spec([PhysicsSpec('em', 'em_fdfd_ez'), PhysicsSpec('em2', 'em_fdfd_ez', mesh='other')],
                            [MeshSpec(mode='uniform', dx=_MESH_FINE_DX),
                             MeshSpec('other', mode='uniform', dx=_MESH_COARSE_DX)])
    add('split_em_rejected',
        bool(_messages(validate(em_split, registry), 'error', ('physics', 'em2'), 'EM physics share one mesh')))
    pyroelectric = _meshes_spec([PhysicsSpec('heat', 'heat'), PhysicsSpec('es', 'electrostatics', mesh='other')],
                                [MeshSpec(mode='uniform', dx=_MESH_FINE_DX),
                                 MeshSpec('other', mode='uniform', dx=_MESH_COARSE_DX)],
                                couplings=[CouplingSpec('charge', 'heat_electric_pyroelectric', 'heat', 'es')])
    add('one_mesh_coupling_rejected', bool(_messages(validate(pyroelectric, registry), 'error', ('coupling', 'charge'),
                                                     'within one mesh only')))
    carried = _meshes_spec([PhysicsSpec('flow', 'laminar_flow'), PhysicsSpec('heat', 'heat')],
                           [MeshSpec(mode='uniform', dx=_MESH_FINE_DX)],
                           couplings=[CouplingSpec('carried', 'fluid_heat_convection', 'flow', 'heat')])
    carried.study.type = THERMAL_NOISE_STUDY   # solves heat itself, whose T the coupling also reads
    add('coupling_reading_its_solved_target_rejected', bool(_messages(
        validate(carried, registry), 'error', ('coupling', 'carried'), 'whose solution it also reads')))
    unknown = _meshes_spec([PhysicsSpec('heat', 'heat', mesh='nope')], [MeshSpec(mode='uniform', dx=_MESH_FINE_DX)])
    add('unknown_mesh_rejected', bool(_messages(validate(unknown, registry), 'error', ('physics', 'heat'),
                                                'does not exist')))
    unused = _meshes_spec([PhysicsSpec('heat', 'heat')], [MeshSpec(mode='uniform', dx=_MESH_FINE_DX),
                                                         MeshSpec('spare', mode='uniform', dx=_MESH_COARSE_DX)])
    add('unused_mesh_warning', bool(_messages(validate(unused, registry), 'warning', ('mesh', 'spare'),
                                              'no physics uses')))
    triangle_axes = _meshes_spec([], [MeshSpec(kind=TRIANGLE_MESH, mode='nonuniform', dx=_TRIANGLE_H,
                                               axes=[MeshAxisSpec('x', edges=[1e-6])])])
    add('axes_on_triangles_rejected', bool(_messages(validate(triangle_axes, registry), 'error', ('mesh', 'mesh'),
                                                     'tensor meshes only')))
    on_triangles = _meshes_spec([PhysicsSpec('fluid', 'laminar_flow')], [MeshSpec(kind=TRIANGLE_MESH, dx=_TRIANGLE_H)])
    add('physics_grids_checked', bool(_messages(validate(on_triangles, registry), 'error', ('physics', 'fluid'),
                                                'does not run on a triangles mesh'))
        and solver_grid(on_triangles, on_triangles.physics[0]) == TRIANGLE_MESH)

    plain = _meshes_spec([], [MeshSpec(kind=TRIANGLE_MESH, dx=_TRIANGLE_H)])
    estimate = estimate_mesh(plain, {}, registry)
    expected = TRIANGLE_FILL * 4.0 / math.sqrt(3.0) * _SIZE[0] * _SIZE[1] / _TRIANGLE_H ** 2
    add('triangle_count_uniform', estimate.kind == TRIANGLE_MESH and abs(estimate.n_elements / expected - 1.0) < 1e-3,
        [estimate.n_elements, expected])
    sizing = triangle_sizing(plain, plain.meshes[0], {}, registry)
    add('triangle_h_min_default', math.isclose(sizing.h_min, _TRIANGLE_H / 100.0) and sizing.growth == 1.3,
        [sizing.h_min, sizing.growth])
    dot = GeometrySpec('dot', 'circle', {'cx': 5e-6, 'cy': 2e-6, 'r': 0.5e-6})
    refined = _meshes_spec([], [MeshSpec(kind=TRIANGLE_MESH, mode='nonuniform', dx=_TRIANGLE_H,
                                         refinements=[RefinementSpec('dot', _TRIANGLE_H / 4)])], geometry=[dot])
    refined_count = estimate_mesh(refined, {}, registry).n_elements
    add('triangle_count_refined', refined_count > 1.2 * estimate.n_elements, [refined_count, estimate.n_elements])
    beam = GeometrySpec('beam', 'rectangle', {'x0': 2e-6, 'y0': 1.8e-6, 'x1': 8e-6, 'y1': 2.1e-6})
    solid = _meshes_spec([PhysicsSpec('solid', 'solid_mechanics')], [MeshSpec(kind=TRIANGLE_MESH, dx=_TRIANGLE_H)],
                         geometry=[beam])
    solid.materials = [MaterialSpec('steel', properties={'youngs_modulus': 200e9, 'poisson_ratio': 0.3},
                                    selection=['beam'])]
    sized = estimate_meshes(solid, {}, registry)
    counts = [_fem_solid_counts({}, mesh, solid, 2)[0]
              for mesh in (sized['mesh'], built_mesh_estimates(solid, {}, registry, sized)['mesh'])]
    x, y = element_mesh(solid, {}, registry, 'mesh')[0].centroids().T
    inside = int(np.count_nonzero((x > 2e-6) & (x < 8e-6) & (y > 1.8e-6) & (y < 2.1e-6)))
    add('solid_counts_its_own_elements', counts[1] == inside and abs(counts[0] / inside - 1.0) < _ESTIMATE_RTOL,
        {'sized': counts[0], 'built': counts[1], 'elements in the beam': inside})
    floored = _meshes_spec([PhysicsSpec('heat', 'heat')], [
        MeshSpec(kind=TRIANGLE_MESH, mode='nonuniform', dx=_TRIANGLE_H,
                 refinements=[RefinementSpec('dot', _TRIANGLE_H / 200)])], geometry=[dot])
    lowered = triangle_sizing(floored, floored.meshes[0], {}, registry).h_min
    add('typed_size_lowers_h_min', lowered == _TRIANGLE_H / 200, lowered)
    floored.meshes[0].h_min = _TRIANGLE_H / 150
    refused = _messages(validate(floored, registry), 'error', ('mesh', 'mesh'), 'below the minimum element')
    add('h_min_above_typed_size', len(refused) == 1 and "refinement 1 (dot)" in refused[0], refused)

    report = api.check(split)
    add('check_json_meshes', [record['name'] for record in report['meshes']] == ['fine', 'coarse']
        and [record['cells'] for record in report['meshes']] == [cells['fine'], cells['coarse']]
        and report['transfers'] == [], report['meshes'])

    adapted = _meshes_spec([PhysicsSpec('heat', 'heat')], [MeshSpec(mode='uniform', dx=_MESH_FINE_DX)])
    adapted.study = StudySpec(type=STATIONARY_STUDY, adaptation=AdaptationSpec('T_unknown', method='uniform'))
    adapted.derived_values = [DerivedValueSpec('T_max', 'T', [], 'max')]
    data = adapted.to_dict()
    add('adaptation_round_trip', ModelSpec.from_dict(data).to_dict() == data)
    add('adaptation_target_checked', bool(_messages(validate(adapted, registry), 'error', ('study',),
                                                    'adaptation target')))
    adapted.study.adaptation.target = 'T_max'
    adapted.analytic_curves = [AnalyticCurveSpec('T_curve', 'sweep', '0', series='T_max')]
    adapted.rename_derived_value('T_max', 'T_peak')
    add('adaptation_target_renamed', adapted.study.adaptation.target == 'T_peak')
    add('sweep_curve_series_renamed', adapted.analytic_curves[0].series == 'T_peak')

    return checks.result()


_ESTIMATE_RTOL = 0.15   # triangle element estimate / builtin-mesher elements


def _check_triangle_estimate(results_by_name):
    """Estimate / built element ratios of the builtin mesher (uniform, refined circle, thin film, strip
    refined to its own thickness, graded layers at a wall, thin plate and rounded rectangle at the plain element size,
    rib window and PML ring); measured = the largest |ratio - 1|."""
    from .expressions import evaluate_parameters
    from .meshing import estimate_mesh
    from .schema import get_registry
    from .selftests_adaptation import _rib_modes_spec
    from .triangle_meshing import triangulate

    registry = get_registry()
    plain = _meshes_spec([], [MeshSpec(kind=TRIANGLE_MESH, dx=_TRIANGLE_H)])
    dot = GeometrySpec('dot', 'circle', {'cx': 5e-6, 'cy': 2e-6, 'r': 0.5e-6})
    refined = _meshes_spec([], [MeshSpec(kind=TRIANGLE_MESH, mode='nonuniform', dx=_TRIANGLE_H,
                                         refinements=[RefinementSpec('dot', _TRIANGLE_H / 4)])], geometry=[dot])
    # a film thinner than a raster pixel (39 nm) between two pixel-centre rows, refined to its own thickness
    film = GeometrySpec('film', 'rectangle', {'x0': 0.0, 'y0': 2.005e-6, 'x1': _SIZE[0], 'y1': 2.015e-6})
    thin_film = _meshes_spec([], [MeshSpec(kind=TRIANGLE_MESH, mode='nonuniform', dx=_TRIANGLE_H,
                                           refinements=[RefinementSpec('film', 10e-9)])], geometry=[film])
    strip = GeometrySpec('strip', 'rectangle', {'x0': 3e-6, 'y0': 1.9e-6, 'x1': 7e-6, 'y1': 1.96e-6})
    thin_strip = _meshes_spec([], [MeshSpec(kind=TRIANGLE_MESH, mode='nonuniform', dx=_TRIANGLE_H,
                                            refinements=[RefinementSpec('strip', 60e-9)])], geometry=[strip])
    wall_layers = _meshes_spec([], [MeshSpec(kind=TRIANGLE_MESH, dx=_TRIANGLE_H, boundary_layers=[
        MeshBoundaryLayerSpec('y_lo', 20e-9, 1.3, 6)])])
    # no size rule at a sharp thin plate (the angle rule splits its sides); fine corner arcs, coarse sides
    plate = GeometrySpec('plate', 'rectangle', {'x0': 2e-6, 'y0': 2e-6, 'x1': 8e-6, 'y1': 2.03e-6})
    thin_plate = _meshes_spec([], [MeshSpec(kind=TRIANGLE_MESH, dx=_TRIANGLE_H)], geometry=[plate])
    bar = GeometrySpec('bar', 'rounded_rectangle', {'x0': 2e-6, 'y0': 1.5e-6, 'x1': 8e-6, 'y1': 2.5e-6, 'r': 0.05e-6})
    rounded = _meshes_spec([], [MeshSpec(kind=TRIANGLE_MESH, dx=_TRIANGLE_H)], geometry=[bar])
    ringed = _rib_modes_spec(None)
    ringed.meshes = [MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=100e-9)]
    walled = ringed.copy()
    walled.physics[0].settings.update(bc_x_hi='pec', bc_y_lo='pec', bc_y_hi='pec')
    ratios, counts = {}, {}
    for name, spec in (('uniform', plain), ('refined_circle', refined), ('thin_film', thin_film),
                       ('thin_strip', thin_strip), ('wall_layers', wall_layers), ('thin_plate', thin_plate),
                       ('rounded_corners', rounded)):
        built = triangulate(spec, {}, registry).n_elements
        estimate = estimate_mesh(spec, {}, registry).n_elements
        ratios[name], counts[name] = estimate / built, {'estimate': estimate, 'built': built}
    rib_parameters = evaluate_parameters(ringed.parameters)   # the rib geometry is written in its parameters
    ring_mesh = triangulate(ringed, rib_parameters, registry)
    built_window = int(np.sum(ring_mesh.pml_faces == 0))
    built_ring = ring_mesh.n_elements - built_window
    total = estimate_mesh(ringed, rib_parameters, registry).n_elements
    window = estimate_mesh(walled, rib_parameters, registry).n_elements   # same window raster, no ring
    ratios['rib_window'], counts['rib_window'] = window / built_window, {'estimate': window, 'built': built_window}
    ratios['rib_ring'] = (total - window) / max(built_ring, 1)
    counts['rib_ring'] = {'estimate': total - window, 'built': built_ring}
    error = max(abs(ratio - 1.0) for ratio in ratios.values())
    return {'measured': error, 'expected': 0.0, 'error': error, 'tolerance': _ESTIMATE_RTOL,
            'details': {'ratios': ratios, 'counts': counts}}


def _direct_heat_spec(mesh_kind, element_size=_TRIANGLE_H):
    """Steady heat conduction on one mesh of parameter size h, cpu backend, on a sparse_direct node of SuperLU (never
    swapped by the fit guard: the factor stays in the memory estimate; the library with a size limit)."""
    spec = _meshes_spec([PhysicsSpec('heat', 'heat', solvers={'linear': 'direct'}, features=[
        FeatureSpec('cold', 'temperature', ['x_lo'], {'temperature': 293.15})])],
                        [MeshSpec(kind=mesh_kind, mode='uniform', dx='h')])
    spec.parameters = [ParameterSpec('h', element_size)]
    spec.materials = [MaterialSpec('solid', properties={'k': 1.0, 'rho': 1000.0, 'cp': 1000.0}, selection=['all'])]
    spec.solvers = [SolverSpec('direct', 'sparse_direct', {'back_end': 'scipy_splu'})]
    spec.solver_defaults = SolverDefaultsSpec(backend='cpu')
    spec.study = StudySpec(type=STATIONARY_STUDY)
    return spec


def _check_mesh_before_refusal(results_by_name):
    """Every sub-check pass / fail; error = number of failed sub-checks, tolerance 0."""
    from unittest import mock

    from .. import api
    from ..core import host_memory
    from ..solvers.direct_estimates import SPLU_LIMIT_UNKNOWNS
    from .builder import ModelError, build
    from .meshing import backend_memory, built_mesh_estimates, element_mesh_bytes, estimate_memory, estimate_meshes
    from .schema import get_registry
    from .validate import validate

    registry = get_registry()
    checks = SubChecks()
    add = checks.add
    mesh_path, physics_path = ('mesh', 'mesh'), ('physics', 'heat')

    def findings(issues, path, text):   # [[level, awaits_mesh], ...] of the issues at path containing text
        return [[issue.level, issue.awaits_mesh] for issue in issues if issue.path == path and text in issue.message]

    def n_errors(issues):
        return sum(1 for issue in issues if issue.level == 'error')

    def host_bytes(spec, size):
        return backend_memory(spec, estimate_memory(spec, {'h': size}, registry)).host

    warned, refused = [['warning', True]], [['error', False]]
    spec = _direct_heat_spec(TRIANGLE_MESH)
    sized = estimate_meshes(spec, {'h': _TRIANGLE_H}, registry)
    built = built_mesh_estimates(spec, {'h': _TRIANGLE_H}, registry, sized)
    mesh_bytes = element_mesh_bytes(sized['mesh'])
    budget = 2 * mesh_bytes   # room for the mesh, none for the solve
    solve_bytes = host_bytes(spec, _TRIANGLE_H)
    add('model_is_valid', n_errors(validate(spec, registry)) == 0,
        [issue.message for issue in validate(spec, registry) if issue.level == 'error'])
    add('budget_between_mesh_and_solve', budget < solve_bytes, {'budget': budget, 'solve': solve_bytes})

    # memory: a warning on the size-based counts, an error on the built ones
    issues = validate(spec, registry, mesh_estimate=sized, host_budget=budget)
    add('memory_waits_for_the_mesh', findings(issues, mesh_path, 'estimated host memory') == warned
        and n_errors(issues) == 0, findings(issues, mesh_path, 'estimated host memory'))
    issues = validate(spec, registry, mesh_estimate=built, host_budget=budget)
    add('memory_refused_on_built_counts', findings(issues, mesh_path, 'estimated host memory') == refused,
        findings(issues, mesh_path, 'estimated host memory'))
    tensor = _direct_heat_spec(TENSOR_MESH)
    issues = validate(tensor, registry, host_budget=host_bytes(tensor, _TRIANGLE_H) // 2)
    add('memory_refused_on_tensor_mesh', findings(issues, mesh_path, 'estimated host memory') == refused,
        findings(issues, mesh_path, 'estimated host memory'))

    # direct-solver size limit of a definition: the same on counts above it
    large = {'mesh': replace(sized['mesh'], n_nodes=SPLU_LIMIT_UNKNOWNS, n_edges=SPLU_LIMIT_UNKNOWNS)}
    issues = validate(spec, registry, mesh_estimate=large)
    add('size_limit_waits_for_the_mesh', findings(issues, physics_path, 'exceed the') == warned
        and n_errors(issues) == 0, findings(issues, physics_path, 'exceed the'))
    issues = validate(spec, registry, mesh_estimate={'mesh': replace(large['mesh'], counts_built=True)})
    add('size_limit_refused_on_built_counts', findings(issues, physics_path, 'exceed the') == refused,
        findings(issues, physics_path, 'exceed the'))
    # another error of the same callback stays one on estimated counts
    unanchored = _direct_heat_spec(TRIANGLE_MESH)
    unanchored.physics[0].features = []
    issues = validate(unanchored, registry, mesh_estimate=large)
    add('other_errors_stay', findings(issues, physics_path, 'temperature anchor') == refused
        and findings(issues, physics_path, 'exceed the') == warned, findings(issues, physics_path, ''))

    # a mesh that does not fit by itself is refused before meshing
    issues = validate(spec, registry, mesh_estimate=sized, host_budget=mesh_bytes // 2)
    add('unbuildable_mesh_refused', findings(issues, mesh_path, 'the mesh itself does not fit') == refused,
        findings(issues, mesh_path, 'the mesh itself does not fit'))

    # sweep value h / 2 over a budget the base model meets
    for name, model, expected in (('triangles', spec, 'warning'), ('tensor', tensor, 'error')):
        swept = model.copy()
        swept.study.sweep = SweepSpec('h', [_TRIANGLE_H, 0.5 * _TRIANGLE_H])
        levels = [issue.level for issue in validate(swept, registry, host_budget=host_bytes(model, _TRIANGLE_H) + 1)
                  if issue.path == ('study',) and 'sweep value 2' in issue.message]
        add(f'sweep_value_{name}', levels == [expected], levels)

    # check and build: the mesh is made, then the model refused on its counts
    report = api.check(spec, host_budget=budget)
    add('check_judges_built_counts', report['n_errors'] == 1
        and report['mesh']['n_elements'] == built['mesh'].n_elements,
        [report['n_errors'], report['mesh']['n_elements'], built['mesh'].n_elements])

    def refused_build(available):   # (texts of the refusal, log lines) of a build with that much RAM available
        lines = []
        with mock.patch.object(host_memory, 'available_bytes', return_value=available):
            try:
                build(spec, registry, log=lambda level, text: lines.append(text)).close()
            except ModelError as exc:
                return [issue.message for issue in exc.issues], lines
        return [], lines

    for name, available, text, meshed in (('build_meshes_then_refuses', budget, 'estimated host memory', True),
                                          ('build_refuses_unbuildable_mesh', mesh_bytes // 2,
                                           'the mesh itself does not fit', False)):
        messages, lines = refused_build(available)
        add(name, len(messages) == 1 and text in messages[0]
            and any('built before the memory check' in line for line in lines) == meshed, messages)

    return checks.result()


MESH_SELFTEST_CASES = (
    SelfTestCase(
        name='mesh_tensor_options',
        label='Tensor mesh options: anisotropic, bands, custom axes, outer grading',
        description='CPU checks of the graded tensor-mesh options (no model run, no GPU) on mesh estimates of '
                    'physics-free models. A 10 x 4 um domain (base 100 nm): a waveguide band refined to 20 nm along y '
                    'only (dx_x = base: 100 equal x cells, 20 cells of 20 nm across the 0.4 um core); an x band '
                    '4-5 um at 25 nm with the x max_ratio 1.3 (cells <= 1.02 x 25 nm inside, ratio <= 1.05 x 1.3, y '
                    'untouched); custom y segments geometric 20 cells ratio 0.2 to 1 um, tanh 40 cells ratio 5 to 3 '
                    'um, geometric 20 cells ratio 5 to the end (exact ends and ratios) and custom x edges every 1 um '
                    '(0 and the end added: 10 cells); segment_widths tanh 31 cells ratio 8 (sum, ratio, symmetry). '
                    'A 1 x 1 mm domain (base 1 um) with a 2 um dot at 0.2 um and outer grading to 100 um at ratio '
                    '1.3: fewer than 200 cells per axis (1000 at the base size), largest cell 50-125 um, ratio <= '
                    '1.05 x 1.3. A 3D '
                    'z axis of 12 tanh cells (ratio 3), the spec round trip of the new fields and a z axis entry '
                    'rejected in 2D. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_mesh_options,
        max_wall_time=60.0),
    SelfTestCase(
        name='mesh_per_physics_spec',
        label='Per-physics meshes, triangle sizes and adaptation: spec and validation',
        description='CPU checks of the S7.2 / S7.5 / S7.7 spec (no physics built, no GPU) on a 10 x 4 um domain: a '
                    'legacy "mesh" object loads as meshes[0] (and with "meshes" too is refused); a dict in place of a '
                    'spec object is refused; heat on a uniform '
                    '100 nm mesh and electric_currents on a 200 nm one give per-mesh estimates of 4000 and 1000 cells, '
                    'a memory estimate equal to the sum of its per-mesh parts, the heat part equal to heat alone on '
                    'that mesh, and no error at ("meshes",) for several meshes; validation errors for two '
                    'em_fdfd_ez physics on different meshes, a heat_electric_pyroelectric coupling across meshes, a '
                    'fluid_heat_convection into the heat a thermal_noise study solves, an '
                    'unknown mesh name, axes on a triangle mesh and laminar_flow (tensor only) on a triangle mesh '
                    '(solver_grid triangles); '
                    'an unused mesh warning; the triangle element estimate of a physics-free model (TRIANGLE_FILL 2.3 '
                    'x 4 / sqrt(3) x area / h^2 within 1e-3), h_min = h / 100, growth 1.3, and more elements with a '
                    'refined circle; a 6 x 0.3 um beam counts the elements inside it (equal on its built mesh, '
                    'within 15 % before); h_min = h / 200 follows a circle refined to it, and h_min = h / 150 set '
                    'above it is an error; api.check meshes records; an AdaptationSpec round trip, unknown target '
                    'error and target rename (also of a \'sweep\' analytic-curve series). error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_per_physics_spec,
        max_wall_time=60.0),
    SelfTestCase(
        name='mesh_triangle_estimate',
        label='Triangle meshes: element-count estimate vs the builtin mesher',
        description='CPU (no build, no GPU): the element estimate from the size field of the mesher '
                    '(meshing.TRIANGLE_FILL / TRIANGLE_EDGE_FILL) '
                    'against the elements fem.mesher builds for a physics-free 10 x 4 um window at h 250 nm, the same '
                    'with a 0.5 um circle refined to h / 4 (graded), the same with a 10 nm film across the window '
                    'refined to 10 nm (thinner than a pixel of the estimate), with a strip of 4 x 0.06 um refined to its '
                    'own thickness (one whole row), with six graded layers from 20 nm at a wall, an '
                    'unrefined sharp plate of 6 x 0.03 um and a 6 x 1 um bar with corners of 50 nm, and the TFLN '
                    'rib of adaptation_rib_modes at h 100 nm with its cpml faces: window elements (estimate of the '
                    'pec-walled twin) and PML ring elements apart. measured = the largest |estimate / built - 1|; '
                    'passes at <= 0.15.',
        specs=lambda: {},
        check=_check_triangle_estimate,
        max_wall_time=60.0),
    SelfTestCase(
        name='mesh_before_refusal',
        label='A model is refused on its built mesh, not on an estimated element count',
        description='CPU (no run, no GPU): steady heat conduction on a 10 x 4 um window, triangles of 250 nm, on a '
                    'sparse_direct node of SuperLU. With a RAM budget of twice the mesh arrays (below what the solve '
                    'needs) validation gives a warning that awaits the mesh (Issue.awaits_mesh) and no error on the '
                    'estimated counts, an error on the counts of the built mesh; the same for node and edge counts '
                    'above the host SuperLU limit (a missing temperature anchor stays an error beside it). A tensor '
                    'mesh over its budget is an error at once, and so is a mesh whose arrays alone exceed the budget. '
                    'A sweep value of half the element size over the budget warns on triangles and is an error on a '
                    'tensor mesh. api.check reports one error on the built element count; builder.build with the '
                    'available RAM patched to the budget meshes first and then refuses, and refuses without meshing '
                    'when the mesh cannot fit. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_mesh_before_refusal,
        max_wall_time=60.0),
)
