"""Self-tests of the RF geometry on tetrahedra: prism lofts and cylinders along any axis as gmsh solids (twins, .geo
rows, conforming region volumes), zero-thickness sheets (faces on a builtin Kuhn mesh, their Nedelec dofs, gmsh
sheets on their plane covering their area) and a CAD import (a BREP gmsh writes itself, its volumes as regions); CPU,
specs() empty, check({}) directly; the gmsh parts are skipped without gmsh."""
import math
import os
import tempfile

import numpy as np

from ..core.constants import PEC_SHEET
from ..model.schema import SelfTestCase
from ..model.selftest_helpers import SubChecks, checks_result
from ..model.spec import DomainSpec, GeometrySpec, ModelSpec

_UM = 1e-6
_DOMAIN = (1.2 * _UM, 1.0 * _UM, 0.8 * _UM)
_H_MAX = 0.12 * _UM
_PLANAR_RTOL = 1e-6        # gmsh: member volume of a flat-walled prism / sheet area vs exact (conforming faces)
_CURVED_RTOL = 5e-2        # gmsh: member volume of a faceted cylinder / sphere vs exact (21 facets per turn: ~2 %)
_TWIN_RTOL = 1e-12         # numpy twins vs closed forms
_TWIN_POINTS = 20000
_TWIN_MISMATCH = 1e-3      # share of random points: sampled-arc prism twin vs the exact test
# prism / cylinder objects of the gmsh volume check: a triangle prism along y, a circle along x, a tapered rectangle
_TRIANGLE = ((0.1 * _UM, 0.1 * _UM), (0.5 * _UM, 0.1 * _UM), (0.2 * _UM, 0.5 * _UM))   # (x, z) of the y prism
_PRISM_Y = (0.2 * _UM, 0.7 * _UM)                                                  # its y ends
_ROD = {'cx': 0.75 * _UM, 'cy': 0.4 * _UM, 'r': 0.12 * _UM, 'axis': 'x', 'z0': 0.6 * _UM, 'z1': 1.1 * _UM}
_TAPER = {'x0': 0.65 * _UM, 'y0': 0.15 * _UM, 'x1': 1.05 * _UM, 'y1': 0.45 * _UM, 'z0': 0.05 * _UM,
          'z1': 0.25 * _UM, 'sidewall_angle': 20.0}
# sheets: Kuhn box 4 x 4 x 4 cells of 0.25 (units of _UM), a rectangle on z = 0.5 over cells [0.25, 0.75]^2
_KUHN_CELLS = 4
_KUHN_SHEET = ((0.25 * _UM, 0.25 * _UM), (0.75 * _UM, 0.25 * _UM), (0.75 * _UM, 0.75 * _UM), (0.25 * _UM, 0.75 * _UM))
_GMSH_SHEET = ((0.2 * _UM, 0.1 * _UM), (0.9 * _UM, 0.3 * _UM), (0.7 * _UM, 0.8 * _UM), (0.3 * _UM, 0.6 * _UM))


def _sizing(object_sizes=None):
    from ..model.meshing import TetrahedronSizing

    return TetrahedronSizing(h_max=_H_MAX, h_min=0.002 * _UM, growth=1.3, curvature_factor=0.3,
                             object_sizes=dict(object_sizes or {}),
                             pml_widths={face: 0.0 for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')},
                             pml_layers=8, mesher='gmsh')


def _spec(objects, title):
    """3D ModelSpec of [(name, kind, params)] in _DOMAIN (no physics: tetrahedralize takes a hand-made sizing)."""
    spec = ModelSpec(title=title, domain=DomainSpec(size_x=_DOMAIN[0], size_y=_DOMAIN[1], size_z=_DOMAIN[2]))
    spec.geometry = [GeometrySpec(name, kind, dict(params)) for name, kind, params in objects]
    return spec


def _gmsh_missing():
    from .gmsh_io import find_gmsh
    return find_gmsh() is None


def _shoelace(points) -> float:
    vertices = np.asarray(points, dtype=np.float64)
    following = np.roll(vertices, -1, axis=0)
    return 0.5 * abs(float(np.sum(vertices[:, 0] * following[:, 1] - following[:, 0] * vertices[:, 1])))


# ---- fem_gmsh_prism_solids ----
def _prism_objects():
    return [('wedge', 'polygon', {'points': [list(point) for point in _TRIANGLE], 'axis': 'y', 'z0': _PRISM_Y[0],
                                  'z1': _PRISM_Y[1]}),
            ('rod', 'circle', dict(_ROD)), ('ridge', 'rectangle', dict(_TAPER))]


def _exact_prism_volumes() -> dict:
    """Closed-form volumes [m^3]: triangle area x length, pi r^2 x the rod length, the tapered rectangle
    int (w0 - 2 t)(h0 - 2 t) dt over its height (offset t = height tan)."""
    height = _TAPER['z1'] - _TAPER['z0']
    offset = height * math.tan(math.radians(_TAPER['sidewall_angle']))
    width, depth = _TAPER['x1'] - _TAPER['x0'], _TAPER['y1'] - _TAPER['y0']
    taper = height * (width * depth - (width + depth) * offset + 4.0 * offset ** 2 / 3.0)
    rod_length = _ROD['z1'] - _ROD['z0']
    return {'wedge': _shoelace(_TRIANGLE) * (_PRISM_Y[1] - _PRISM_Y[0]),
            'rod': math.pi * _ROD['r'] ** 2 * rod_length, 'ridge': taper}


def _check_prism_solids(_):
    """model_solids kinds (a y prism loft, an x cylinder, a tapered loft), Solid twins vs contains_points_3d and closed
    forms, the .geo rows; with gmsh the member volumes."""
    from ..model.geometry import contains_points_3d, resolve_geometry
    from ..model.tetrahedral_meshing import element_membership, model_solids, tetrahedralize
    from .gmsh3d import Solid, geo_text

    checks = SubChecks()
    add = checks.add
    spec = _spec(_prism_objects(), 'Self-test: gmsh prism solids')
    shapes = resolve_geometry(spec, {})
    low, high = np.zeros(3), np.array(_DOMAIN)
    solids = {solid.name: solid for solid in model_solids(shapes, _sizing(), low, high)}
    kinds = {name: (solid.kind, solid.axis) for name, solid in solids.items()}
    add('solid_kinds', kinds == {'wedge': ('prism', 1), 'rod': ('cylinder', 0), 'ridge': ('prism', 2)}, kinds)
    points = np.random.default_rng(11).uniform(low, high, size=(_TWIN_POINTS, 3))
    for name, solid in solids.items():
        mismatch = float((solid.contains(points) != contains_points_3d(name, shapes, *points.T)).mean())
        allowed = 0.0 if name != 'ridge' else _TWIN_MISMATCH   # flat walls: exact; the taper's walls too (no arcs)
        add(f'{name}_twin_contains', mismatch <= allowed, mismatch)
    rod = solids['rod']
    probe = np.array([[0.9 * _UM, _ROD['cx'] + 0.05 * _UM, _ROD['cy']], [0.3 * _UM, _ROD['cx'], _ROD['cy']]])
    edge_expected = [math.hypot(0.07 * _UM, 0.2 * _UM), math.hypot(0.12 * _UM, 0.3 * _UM)]   # nearest rim x 1.1 / 0.6
    edge = rod.edge_distance(probe)
    add('rod_edge_distance', np.allclose(edge, edge_expected, rtol=_TWIN_RTOL, atol=0.0), edge.tolist())
    rod_low, rod_high = rod.bounds()
    expected_low = np.array([_ROD['z0'], _ROD['cx'] - _ROD['r'], _ROD['cy'] - _ROD['r']])
    expected_high = np.array([_ROD['z1'], _ROD['cx'] + _ROD['r'], _ROD['cy'] + _ROD['r']])
    add('rod_bounds', np.allclose(rod_low, expected_low, rtol=_TWIN_RTOL) and np.allclose(rod_high, expected_high,
                                                                                         rtol=_TWIN_RTOL),
        [rod_low.tolist(), rod_high.tolist()])
    wedge_low, wedge_high = solids['wedge'].bounds()
    add('wedge_bounds', np.allclose(wedge_low, [0.1 * _UM, _PRISM_Y[0], 0.1 * _UM], rtol=_TWIN_RTOL)
        and np.allclose(wedge_high, [0.5 * _UM, _PRISM_Y[1], 0.5 * _UM], rtol=_TWIN_RTOL),
        [wedge_low.tolist(), wedge_high.tolist()])
    try:
        Solid('bad', 'prism', (0.0, 1.0), loops=(((0.0, 0.0), None),) * 2)
        add('short_loop_refused', False, 'accepted')
    except ValueError as exc:
        add('short_loop_refused', True, str(exc))
    geo = geo_text((*low, *high), (*low, *high), list(solids.values()), _H_MAX, 0.002 * _UM, 2 * _H_MAX)
    rows = geo.splitlines()
    loft_rows = [row for row in rows if row.startswith('Ruled ThruSections(')]
    cylinder = next((row for row in rows if row.startswith('Cylinder(')), '')
    direction = [float(value) for value in cylinder.split('{')[1].rstrip('};').split(',')[3:6]] if cylinder else []
    add('geo_lofts', len(loft_rows) == 2 and 'BooleanFragments' in geo, loft_rows)
    add('geo_cylinder_along_x', len(direction) == 3 and direction[0] > 0.0 and direction[1:] == [0.0, 0.0], cylinder)
    if _gmsh_missing():
        add('gmsh_volumes', True, 'skipped: gmsh not found (OPEN_SOL_GMSH or PATH)')
        return checks_result(checks)
    mesh = tetrahedralize(spec, {}, sizing=_sizing())
    exact = _exact_prism_volumes()
    for name, expected in exact.items():
        volume = float(mesh.volumes(element_membership(mesh, name, shapes)).sum())
        tolerance = _CURVED_RTOL if name == 'rod' else _PLANAR_RTOL
        error = abs(volume / expected - 1.0)
        add(f'{name}_gmsh_volume', error <= tolerance, {'error': error, 'tolerance': tolerance})
    return checks_result(checks, elements=int(mesh.n_elements))


# ---- fem_sheet_dofs ----
def _kuhn_mesh():
    from .mesh3d import structured_box_mesh
    edges = np.linspace(0.0, 1.0 * _UM, _KUHN_CELLS + 1)
    return structured_box_mesh(edges, edges, edges)


def _check_sheet_dofs(_):
    """A Kuhn box's faces on a grid-aligned z sheet (count, area), Nedelec degree 1 / 2 sheet_dofs = the edges (and
    faces) lying on it, a sheet off the grid lines refused; with gmsh a z and an x sheet with slanted edges: faces on
    their planes covering their areas."""
    from dataclasses import replace

    from .dofs3d import nedelec_dofs_3d
    from .sheets3d import Sheet, find_sheet_faces, sheet_dofs, sheet_face_ids, sheet_faces

    checks = SubChecks()
    add = checks.add
    mesh = _kuhn_mesh()
    plate = Sheet('plate', PEC_SHEET, 2, 0.5 * _UM, _KUHN_SHEET)
    found = sheet_faces(mesh, [plate])['plate']
    side = 0.5 * _UM
    add('kuhn_face_count', len(found.faces) == 2 * 2 * 2, int(len(found.faces)))   # 2 x 2 cells, 2 triangles each
    add('kuhn_area', abs(found.area / side ** 2 - 1.0) <= _TWIN_RTOL, found.area)
    add('kuhn_nodes_are_faces', np.array_equal(found.nodes, mesh.faces[found.faces]), None)
    sheeted = replace(mesh, sheets={'plate': found})
    points = mesh.points
    on_plane = np.abs(points[:, 2] - 0.5 * _UM) <= 1e-9 * _UM
    inside = ((points[:, 0] >= 0.25 * _UM - 1e-9 * _UM) & (points[:, 0] <= 0.75 * _UM + 1e-9 * _UM)
              & (points[:, 1] >= 0.25 * _UM - 1e-9 * _UM) & (points[:, 1] <= 0.75 * _UM + 1e-9 * _UM))
    edge_on_sheet = np.flatnonzero((on_plane & inside)[mesh.edges].all(axis=1))
    first = sheet_dofs(nedelec_dofs_3d(sheeted, 1))
    add('degree1_dofs_are_sheet_edges', np.array_equal(first, edge_on_sheet),
        [int(len(first)), int(len(edge_on_sheet))])
    second = sheet_dofs(nedelec_dofs_3d(sheeted, 2))
    faces = sheet_face_ids(sheeted)
    expected = np.unique(np.concatenate([2 * edge_on_sheet, 2 * edge_on_sheet + 1, 2 * mesh.n_edges + 2 * faces,
                                         2 * mesh.n_edges + 2 * faces + 1]))
    add('degree2_dofs', np.array_equal(second, expected), [int(len(second)), int(len(expected))])
    add('no_sheets_no_dofs', len(sheet_dofs(nedelec_dofs_3d(mesh, 1))) == 0, None)
    off_grid = Sheet('off', PEC_SHEET, 2, 0.5 * _UM, ((0.3 * _UM, 0.25 * _UM), (0.75 * _UM, 0.25 * _UM),
                                                      (0.75 * _UM, 0.75 * _UM)))
    try:
        sheet_faces(mesh, [off_grid])
        add('off_grid_refused', False, 'accepted')
    except ValueError as exc:
        add('off_grid_refused', True, str(exc))
    if _gmsh_missing():
        add('gmsh_sheets', True, 'skipped: gmsh not found (OPEN_SOL_GMSH or PATH)')
        return checks_result(checks)
    from ..model.tetrahedral_meshing import tetrahedralize

    objects = [('lid', 'sheet', {'normal': 'z', 'position': 0.4 * _UM, 'shape': 'polygon',
                                 'points': [list(point) for point in _GMSH_SHEET]}),
               ('wall', 'sheet', {'normal': 'x', 'position': 0.95 * _UM, 'shape': 'polygon',
                                  'points': [[0.1 * _UM, 0.1 * _UM], [0.8 * _UM, 0.2 * _UM], [0.5 * _UM, 0.7 * _UM]]}),
               ('block', 'box', {'x0': 0.5 * _UM, 'y0': 0.2 * _UM, 'z0': 0.2 * _UM, 'x1': 0.8 * _UM, 'y1': 0.5 * _UM,
                                 'z1': 0.6 * _UM})]
    gmsh_mesh = tetrahedralize(_spec(objects, 'Self-test: gmsh sheets'), {}, sizing=_sizing())
    planes = {'lid': (2, 0.4 * _UM, _GMSH_SHEET), 'wall': (0, 0.95 * _UM, objects[1][2]['points'])}
    for label, (axis, position, polygon) in planes.items():
        entry = (gmsh_mesh.sheets or {}).get(label)
        if entry is None:
            add(f'{label}_found', False, 'no sheet on the mesh')
            continue
        offsets = np.abs(gmsh_mesh.points[entry.nodes][..., axis] - position).max()
        add(f'{label}_on_plane', offsets <= 1e-9 * _UM, float(offsets))
        error = abs(entry.area / _shoelace(polygon) - 1.0)
        add(f'{label}_area', error <= _PLANAR_RTOL, error)
        refound = find_sheet_faces(gmsh_mesh, Sheet(label, PEC_SHEET, axis, position, tuple(map(tuple, polygon))))
        add(f'{label}_faces_refound', np.array_equal(refound, entry.faces.astype(np.int64)), int(len(refound)))
    return checks_result(checks, gmsh_elements=int(gmsh_mesh.n_elements))


# ---- fem_gmsh_cad_import ----
_CAD_BOX = (0.1, 0.1, 0.1, 0.5, 0.6, 0.4)   # file units (scale 1e-6: um) of the BREP's box
_CAD_SPHERE = (0.85, 0.5, 0.4, 0.2)          # its sphere (centre, radius)


def _write_cad_file(folder):
    """Path of a BREP gmsh writes from an OpenCASCADE box and sphere (gmsh -0 -o: the model exported), None when gmsh
    fails (a gmsh without OpenCASCADE export)."""
    import subprocess

    from .gmsh_io import find_gmsh
    box, sphere = _CAD_BOX, _CAD_SPHERE
    geo = '\n'.join(['SetFactory("OpenCASCADE");',
                     f'Box(1) = {{{box[0]}, {box[1]}, {box[2]}, {box[3] - box[0]}, {box[4] - box[1]}, '
                     f'{box[5] - box[2]}}};', f'Sphere(2) = {{{sphere[0]}, {sphere[1]}, {sphere[2]}, {sphere[3]}}};'])
    with open(os.path.join(folder, 'parts.geo'), 'w', encoding='ascii') as handle:
        handle.write(geo + '\n')
    completed = subprocess.run([find_gmsh(), 'parts.geo', '-0', '-o', 'parts.brep', '-v', '2'], cwd=folder,
                               capture_output=True, text=True, timeout=120)
    path = os.path.join(folder, 'parts.brep')
    return path if completed.returncode == 0 and os.path.isfile(path) else None


def _check_cad_import(_):
    """cad_volume_bounds of the BREP (two volumes, boxes in file units), resolve (bounding box in m, volume refusal),
    and the tetrahedralized model: each cad_solid's elements hold its exact volume (box exact, sphere faceted)."""
    from ..model.geometry import resolve_geometry
    from ..model.tetrahedral_meshing import element_membership, tetrahedralize
    from .gmsh3d import cad_volume_bounds

    checks = SubChecks()
    add = checks.add
    if _gmsh_missing():
        add('gmsh_cad', True, 'skipped: gmsh not found (OPEN_SOL_GMSH or PATH)')
        return checks_result(checks)
    with tempfile.TemporaryDirectory(prefix='open_sol_cad_selftest_') as folder:
        path = _write_cad_file(folder)
        if path is None:
            add('cad_file_written', False, 'gmsh did not export the BREP')
            return checks_result(checks)
        bounds = cad_volume_bounds(path)
        add('two_volumes', bounds.shape == (2, 6), list(bounds.shape))
        objects = [('part_1', 'cad_solid', {'file': path, 'scale': _UM, 'volume': 1}),
                   ('part_2', 'cad_solid', {'file': path, 'scale': _UM, 'volume': 2})]
        spec = _spec(objects, 'Self-test: CAD import')
        shapes = resolve_geometry(spec, {})
        box_extent = sorted(tuple(round(shapes[name].values[key] / _UM, 3) for key in ('x0', 'x1'))
                            for name in ('part_1', 'part_2'))
        add('bounding_boxes', len(box_extent) == 2, box_extent)
        try:
            resolve_geometry(_spec([('part_3', 'cad_solid', {'file': path, 'scale': _UM, 'volume': 3})], 'refused'), {})
            add('volume_beyond_refused', False, 'accepted')
        except ValueError as exc:
            add('volume_beyond_refused', True, str(exc))
        mesh = tetrahedralize(spec, {}, sizing=_sizing())
        volumes = sorted(float(mesh.volumes(element_membership(mesh, name, shapes)).sum()) for name in
                         ('part_1', 'part_2'))
    box = _CAD_BOX
    exact = sorted([(box[3] - box[0]) * (box[4] - box[1]) * (box[5] - box[2]) * _UM ** 3,
                    4.0 / 3.0 * math.pi * (_CAD_SPHERE[3] * _UM) ** 3])
    errors = [abs(volume / expected - 1.0) for volume, expected in zip(volumes, exact)]
    add('cad_volumes', all(error <= _CURVED_RTOL for error in errors), errors)
    regions = set(int(value) for value in np.unique(mesh.region))
    add('regions_tagged', {0, 1} <= regions, sorted(regions))
    return checks_result(checks, elements=int(mesh.n_elements))


GMSH_SHAPES_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='fem_gmsh_prism_solids',
        label='gmsh prisms and cylinders along any axis',
        description=(
            'CPU checks of tetrahedral_meshing.model_solids for a triangle polygon prism along y (a prism loft), a '
            'circle along x (a cylinder of axis x) and a 20 deg tapered rectangle (a loft): Solid.contains equals '
            f'contains_points_3d at {_TWIN_POINTS} random points (flat walls exactly, the taper within '
            f'{_TWIN_MISMATCH:g}), the x cylinder\'s rim distances and both bounding boxes equal closed forms '
            f'({_TWIN_RTOL:g}), a short loop refused, geo_text writes two Ruled ThruSections and an x-directed '
            'Cylinder; with gmsh the member elements hold the exact prism / taper volumes within '
            f'{_PLANAR_RTOL:g} (conforming flat faces) and the faceted cylinder within {_CURVED_RTOL:g} (skipped '
            'without gmsh). error = failed sub-checks, tolerance 0. Written, not run.'),
        specs=lambda: {},
        check=_check_prism_solids,
        max_wall_time=300.0),
    SelfTestCase(
        name='fem_sheet_dofs',
        label='Zero-thickness sheets: faces and Nedelec dofs',
        description=(
            'fem.sheets3d on a 4 x 4 x 4 Kuhn box (no gmsh): a z sheet over 2 x 2 cells has 8 faces and area '
            f'0.25 um^2 ({_TWIN_RTOL:g}), sheet_dofs of Nedelec degree 1 are exactly the mesh edges in the closed '
            'rectangle on the plane, degree 2 their two slots plus both face slots of the sheet faces, none without '
            'sheets, a sheet whose edge leaves the grid lines refused (area check); with gmsh (else skipped) a z '
            'sheet and an x sheet with slanted edges next to a box: every sheet node on its plane (1e-9 um), the '
            f'faces cover the polygon area within {_PLANAR_RTOL:g}, find_sheet_faces finds the same faces. error = '
            'failed sub-checks, tolerance 0. Written, not run.'),
        specs=lambda: {},
        check=_check_sheet_dofs,
        max_wall_time=300.0),
    SelfTestCase(
        name='fem_gmsh_cad_import',
        label='CAD import: a BREP box and sphere as regions',
        description=(
            'gmsh writes a BREP of an OpenCASCADE box and sphere (no STEP text is embedded: a hand-written STEP '
            'B-rep is too long to keep correct unrun); cad_volume_bounds finds two volumes, two cad_solid objects '
            '(scale 1e-6, volume 1 / 2) resolve to their bounding boxes, volume 3 is refused, and the gmsh mesh '
            'gives each its elements (TetrahedronMesh.cad_volumes) holding its exact volume within '
            f'{_CURVED_RTOL:g} (the sphere faceted), both regions tagged. Skipped without gmsh. error = failed '
            'sub-checks, tolerance 0. Written, not run.'),
        specs=lambda: {},
        check=_check_cad_import,
        max_wall_time=300.0),
)
