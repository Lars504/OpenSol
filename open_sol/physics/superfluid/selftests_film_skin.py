"""Self-tests of film meshes without tetrahedra (MeshSpec.film_only, fem.film_skin): waves around a sphere against the
closed form (no gmsh), a disk with rounded rims from a CAD file against the axisymmetric film."""
import math
import os

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, RefinementSpec
from .selftests import (_ALPHA, _FRACTION, _OUTLINE, _RHO, _SIGMA, _TABLE, _THICKNESS, _column, _film, _modes_study,
                        _spec)
from .selftests_surface import _SPHERE_COUNT, _SPHERE_RADIUS, _SURFACE, _sphere_omega, _sphere_omegas

# ---- superfluid_film_3d_faces_only: second-order elements of R / 6, found within 9e-5
_TOLERANCE = 1e-4


def _sphere_specs():
    middle = 1.4 * _SPHERE_RADIUS
    mesh = MeshSpec(name='faces', kind=TETRAHEDRON_MESH, mode='uniform', dx=_SPHERE_RADIUS / 6.0, film_only=True)
    return {'sphere': _spec(
        'waves around a sphere (faces only)', DomainSpec(*(2.0 * middle,) * 3), mesh, _SURFACE,
        {}, [_film('sphere'), FeatureSpec(_TABLE, 'resonance_table'), FeatureSpec('rest', 'film_table')],
        _modes_study(_SPHERE_COUNT),
        [GeometrySpec('sphere', 'sphere', {'cx': middle, 'cy': middle, 'cz': middle, 'r': _SPHERE_RADIUS})])}


def _film_of(mesh):
    from .space_surface import surface_film_space
    return surface_film_space(mesh, mesh.film_faces, mesh.entities != 0)


def _check_sphere(results_by_name):
    from ...fem.film_skin import turned_skin
    from ...fem.gmsh3d import Solid
    from .space_surface import carry_matrix
    checks, results = SubChecks(), results_by_name['sphere']
    found = np.sort(_column(results, 'frequency'))
    expected = _sphere_omegas(_SPHERE_RADIUS, _sphere_omega) / (2.0 * math.pi)
    checks.add('count', len(found) == len(expected), len(found))
    if len(found) == len(expected):
        checks.add_error('frequency', float(np.abs(found / expected - 1.0).max()), _TOLERANCE, found=found.tolist(),
                         expected=expected.tolist())
    checks.add_relative('area', _column(results, 'area', 'rest')[0], 4.0 * math.pi * _SPHERE_RADIUS ** 2, _TOLERANCE)
    window, ball = (-2.0, -2.0, -2.0, 2.0, 2.0, 2.0), Solid('ball', 'sphere', (0.0, 0.0, 0.0, 1.0))
    coarse, fine = (_film_of(turned_skin(window, [ball], size)) for size in (0.2, 0.12))
    carried = carry_matrix(coarse, fine) @ coarse.dof_points
    checks.add_error('carried', float(np.abs(carried - fine.dof_points).max()), 2e-2)     # flat triangles of 0.2
    away = _film_of(turned_skin(window, [Solid('half', 'sphere', (0.0, 0.0, 0.0, 0.5))], 0.3))
    checks.add_raises('not_carried', lambda: carry_matrix(away, fine))
    _check_edges(checks, window)
    return checks.result()


def _check_edges(checks, window):
    """Small elements beside the rims of a flat cylinder, in rows and even ones: the same faces, still closed."""
    from ...fem.film_edges import LONG
    from ...fem.film_skin import turned_skin
    from ...fem.gmsh3d import Solid
    size, disk = 0.04, [Solid('disk', 'cylinder', (0.0, 0.0, -0.2, 1.0, 0.4))]

    def held(places, _):
        return (np.hypot(places[:, 0], places[:, 1]) < 1.0) & (np.abs(places[:, 2]) < 0.2)
    plain = _film_of(turned_skin(window, disk, 0.3))
    for label, even in (('rows', False), ('even', True)):
        mesh = turned_skin(window, disk, 0.3, (size, even), held)
        space, corners = _film_of(mesh), mesh.faces[mesh.film_faces]
        checks.add_relative(f'{label}_area', space.area, plain.area, 1e-6)
        ends = np.sort(np.stack([corners[:, [k, (k + 1) % 3]] for k in range(3)], axis=1), axis=2)
        shared = np.unique(ends.reshape(-1, 2), axis=0, return_counts=True)[1]
        checks.add(f'{label}_closed', bool((shared == 2).all()), int((shared != 2).sum()))
        places = mesh.points[ends]
        # cut sides stay on the second-order arcs of the coarse mesh, a little off the circle
        rim = np.hypot(np.hypot(places[..., 0], places[..., 1]) - 1.0, np.abs(places[..., 2]) - 0.2) < 1e-3
        beside = rim.all(axis=2).any(axis=1)
        lengths = np.linalg.norm(places[beside, :, 0] - places[beside, :, 1], axis=2).max(axis=1)
        wide = lengths if even else 2.0 * space.element_areas[beside] / lengths
        checks.add_bound(f'{label}_size', float(wide.max()), size * (LONG if even else 1.05))


# ---- superfluid_film_3d_rounded_rim: a disk of 3 um, rims of 50 nm, elements of R / 6
_UM = 1e-6
_DISK, _THICK, _RIM = 3.0, 0.5, 0.05                                                           # [um]


def _outline_specs():
    """The same disk in the axisymmetric type, m = 1; {} without gmsh (the check then passes as skipped)."""
    from ...fem.gmsh_io import find_gmsh
    if find_gmsh() is None:
        return {}
    disk = GeometrySpec('disk', 'rounded_rectangle', {
        'x0': -_DISK * _UM, 'y0': 0.5 * _UM, 'x1': _DISK * _UM, 'y1': (0.5 + _THICK) * _UM, 'r': _RIM * _UM})
    mesh = MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=0.3 * _UM, max_ratio=1.3,
                    refinements=[RefinementSpec('disk', 0.08 * _UM)])
    return {'outline': _spec(
        'waves of a disk with rounded rims', DomainSpec(size_x=1.2 * _DISK * _UM, size_y=(1.0 + _THICK) * _UM), mesh,
        _OUTLINE, {'azimuthal_order': 1, 'wall_curvature': False},
        [_film('disk'), FeatureSpec(_TABLE, 'resonance_table'), FeatureSpec('rest', 'film_table')], _modes_study(2),
        [disk])}


def _drawn(folder, *solid) -> str:
    """Path of a BREP of a solid (.geo rows, file units um, bottom at z = 0) that gmsh writes; '' when it cannot."""
    import subprocess
    from ...fem.gmsh_io import find_gmsh
    with open(os.path.join(folder, 'solid.geo'), 'w', encoding='ascii') as handle:
        handle.write('\n'.join(['SetFactory("OpenCASCADE");', *solid]) + '\n')
    path = os.path.join(folder, 'solid.brep')
    subprocess.run([find_gmsh(), 'solid.geo', '-0', '-o', 'solid.brep', '-v', '2'], cwd=folder,
                   capture_output=True, timeout=60)
    return path if os.path.isfile(path) else ''


def _check_rim(results_by_name):
    import tempfile
    from ...fem.film_skin import skin_with_gmsh
    from ...fem.gmsh3d import CadImport
    from .film_charts import FilmFaces
    from .laws import VanDerWaals
    from .linear import film_about
    from .modes import solve_film_modes
    from .surface_loops import SurfaceLoops
    from .vortex_flow_charts import ChartFlow
    from .vortices_surface import FACETS
    checks = SubChecks()
    if not results_by_name:
        checks.add('skipped', True, 'gmsh not found (set OPEN_SOL_GMSH or put gmsh on PATH)')
        return checks.result()
    side = 2.6 * _DISK * _UM
    meshes = []
    for solid in ((f'Cylinder(1) = {{0, 0, 0, 0, 0, {_THICK}, {_DISK}}};', f'Fillet{{1}}{{1, 3}}{{{_RIM}}}'),
                  (f'Disk(1) = {{0, 0, 0, 2, 0.7}}; Extrude{{0, 0, {_THICK}}}{{ Surface{{1}}; }}',)):
        with tempfile.TemporaryDirectory(prefix='open_sol_film_selftest_') as folder:
            path = _drawn(folder, *solid)
            if not path:
                checks.add('cad_file_written', False, 'gmsh did not write the solid')
                return checks.result()
            meshes.append(skin_with_gmsh((0.0, 0.0, 0.0, side, side, 0.5 * side), [], _DISK * _UM / 6.0, growth=1.3,
                                         solid_volumes=lambda _, held: held.any(axis=1),
                                         cad_imports=[CadImport(path, _UM, (0.5 * side, 0.5 * side, 0.2 * side))]))
    mesh, oval = meshes
    tips = FilmFaces(SurfaceLoops(_film_of(oval), 'the oval')).tips
    checks.add_error('oval_edges_bent', float(np.abs(tips).max()), FACETS)
    space = _film_of(mesh)
    checks.add_bound('triangles', len(mesh.film_faces), 3000)                                 # a million tetrahedra
    x, y, z = np.moveaxis(space.dof_points / _UM - np.array([0.5, 0.5, 0.2]) * side / _UM, -1, 0)
    out, up = np.hypot(x, y) - (_DISK - _RIM), np.abs(z - 0.5 * _THICK) - (0.5 * _THICK - _RIM)
    rim = (out > 1e-6) & (up > 1e-6)
    checks.add_error('nodes_on_rim', float(np.abs(np.hypot(out[rim], up[rim]) / _RIM - 1.0).max()), 1e-3)
    results = results_by_name['outline']
    checks.add_relative('area', space.area, _column(results, 'area', 'rest')[0], 1e-5)
    film = film_about(space, _THICKNESS, VanDerWaals(_ALPHA), density=_RHO, superfluid_density=_FRACTION * _RHO,
                      surface_tension=_SIGMA)
    modes = solve_film_modes(film, 0.0, 2).modes
    expected = float(_column(results, 'frequency')[0])
    checks.add_error('frequency', max(abs(mode.omega.real / (2.0 * math.pi * expected) - 1.0) for mode in modes), 1e-4)
    flow = ChartFlow(SurfaceLoops(space, 'the film'), np.ones(space.n_dofs))
    checks.add('charts', all(len(flow.locate(space.points[row, :1])) == 1
                             for row in range(0, len(space.points), len(space.points) // 12)))
    return checks.result()


FILM_SKIN_CASES = (
    SelfTestCase(
        'superfluid_film_3d_faces_only', 'Superfluid film 3D: a mesh of the faces alone, sphere',
        f'film_only without gmsh: l = 1 (three waves) and l = 2 (five) of a coated sphere and its area to '
        f'{_TOLERANCE:g}; film values carried from one film mesh to a finer one, refused between bodies apart; '
        'small elements beside the rims of a cylinder leave its faces as they were.',
        _sphere_specs, _check_sphere),
    SelfTestCase(
        'superfluid_film_3d_rounded_rim', 'Superfluid film 3D: a mesh of the faces alone, rounded rims',
        'A disk of 3 um with rims of 50 nm from a CAD file: under 3000 triangles, their nodes on the rim to 1e-3 of '
        'its radius, the area to 1e-5 and the lowest pair of waves to 1e-4 of the axisymmetric film; a moving vortex '
        'finds its map at 12 places. An oval disk: its elements follow the tight ends. Skipped without gmsh.',
        _outline_specs, _check_rim),
)
