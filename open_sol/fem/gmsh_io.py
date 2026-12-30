"""Optional gmsh mesher (decision D8): the PSLG written as a .geo (normalised coordinates, the size field as a
background view), `gmsh -2` run as an external process (never imported, linked or vendored), .msh 4.1 ASCII read
back into a RawMesh. Host numpy, scipy inside functions."""
import functools
import math
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

from .mesher import MERGE_TOLERANCE, RawMesh

GMSH_ENVIRONMENT = 'OPEN_SOL_GMSH'   # path of the gmsh executable; else `gmsh` on PATH
GMSH_TIMEOUT = 3600.0                # s
_START_TIMEOUT = 30.0                # s, of `gmsh --version` (gmsh_start_problem)
# system libraries pip's gmsh links but does not bring (its library's NEEDED list) -> Debian / Ubuntu package
_SYSTEM_LIBRARIES = {'libGLU.so.1': 'libglu1-mesa', 'libGL.so.1': 'libgl1', 'libXcursor.so.1': 'libxcursor1',
                     'libXinerama.so.1': 'libxinerama1', 'libXft.so.2': 'libxft2', 'libXrender.so.1': 'libxrender1',
                     'libXfixes.so.3': 'libxfixes3', 'libXext.so.6': 'libxext6', 'libX11.so.6': 'libx11-6',
                     'libfontconfig.so.1': 'libfontconfig1', 'libgomp.so.1': 'libgomp1'}
_FACE_TAGS = frozenset(('x_lo', 'x_hi', 'y_lo', 'y_hi'))
_VIEW_CELLS = 400                    # uniform background-view cells along the longest side at most (then quartered)
_VIEW_REFINE_LEVELS = 20             # quarterings of a background-view cell at most
_VIEW_MAX_CELLS = 4_000_000          # background-view cells at most (~1.7 GB of .pos text: RuntimeError beyond)
_VIEW_SIZE_RATIO = 1.25              # a view cell is quartered only where max / min of its sampled sizes exceeds this
_TRIANGLE_TYPES = {2: 3, 9: 6}       # msh element type -> nodes (3-node / 6-node triangles)
_LINE_TYPES = {1: 2, 8: 3}
# written into every .geo (here and fem.gmsh3d): gmsh reads user option files (~/.gmsh-options, .gmshrc), and a saved
# scaling factor, binary or parametric output would silently change what the readers parse
PINNED_OUTPUT_OPTIONS = ('Mesh.ScalingFactor = 1;', 'Geometry.ScalingFactor = 1;', 'Mesh.Binary = 0;',
                         'Mesh.SaveParametric = 0;')


def geo_number(value) -> str:
    """Plain decimal text of a number for a .geo / .pos file: repr(float), never a numpy repr (numpy 2 writes
    'np.float64(0.25)', which gmsh reads as an unknown option: every point at 0, booleans failing)."""
    return repr(float(value))


def find_gmsh():
    """Path of the gmsh executable (environment OPEN_SOL_GMSH, else gmsh on PATH); None when not found."""
    configured = os.environ.get(GMSH_ENVIRONMENT)
    if configured:
        return configured if os.path.isfile(configured) else shutil.which(configured)
    return shutil.which('gmsh')


def gmsh_start_problem() -> str:
    """'' when the found gmsh program starts (also without one, or when it gives no answer in time: the run decides),
    else why not, in its own words, with a hint. Starts `gmsh --version` once per program and process (~0.1 s): call it
    only for a mesh that uses gmsh."""
    executable = find_gmsh()
    return '' if executable is None else _start_problem(executable, os.stat(executable).st_mtime_ns)


@functools.lru_cache(maxsize=4)
def _start_problem(executable, _modified) -> str:
    try:
        completed = subprocess.run([executable, '--version'], capture_output=True, text=True, timeout=_START_TIMEOUT)
    except subprocess.TimeoutExpired:
        return ''
    except OSError as exc:   # no program of this system, no permission to run it
        return str(exc)
    if completed.returncode == 0:
        return ''
    text = _said(completed)
    hint = _library_hint(text)
    return f'{text}. The {hint}' if hint else text


def _library_hint(text) -> str:
    """'' or the command that installs the system library whose absence `text` reports (the Linux loader's words)."""
    missing = re.search(r'([\w.+-]+\.so[\w.]*): cannot open shared object file', text)
    if missing is None:
        return ''
    package = _SYSTEM_LIBRARIES.get(missing.group(1))
    return (f'system library {missing.group(1)} is missing'
            + (f': sudo apt-get install {package} (Debian / Ubuntu; elsewhere the package with that library), see '
               "INSTALL.md for others it may need" if package else ''))


def mesh_with_gmsh(pslg, size_field, executable=None, timeout=GMSH_TIMEOUT) -> RawMesh:
    """RawMesh of the PSLG by an external gmsh run (Frontal-Delaunay, linear elements: P2 midside nodes and curve
    projection are done by open_sol); RuntimeError when gmsh is missing or fails."""
    executable = executable or find_gmsh()
    if executable is None:
        raise RuntimeError(f'mesher gmsh: executable not found (set {GMSH_ENVIRONMENT} or put gmsh on PATH)')
    with tempfile.TemporaryDirectory(prefix='open_sol_gmsh_') as folder:
        write_size_view(os.path.join(folder, 'size.pos'), pslg.window, size_field)
        write_geo(os.path.join(folder, 'model.geo'), pslg, 'size.pos')
        completed = subprocess.run([executable, 'model.geo', '-2', '-format', 'msh41', '-o', 'model.msh', '-v', '2'],
                                   cwd=folder, capture_output=True, text=True, timeout=timeout)
        msh_path = os.path.join(folder, 'model.msh')
        if completed.returncode != 0 or not os.path.isfile(msh_path):
            raise RuntimeError(f'mesher gmsh: exit code {completed.returncode}; gmsh says: {gmsh_errors(completed)}')
        try:
            nodes, triangles, line_blocks = read_msh(msh_path)
        except (ValueError, IndexError) as exc:   # gmsh may report a .geo error and still exit 0
            raise RuntimeError(f'mesher gmsh: unreadable mesh ({exc!r}); gmsh says: {gmsh_errors(completed)}') from None
    try:
        return _raw_mesh(pslg, nodes, triangles, line_blocks)
    except RuntimeError as exc:   # say what gmsh wrote: its coordinates and messages
        low, high = nodes.min(axis=0), nodes.max(axis=0)
        raise RuntimeError(f'{exc}; gmsh wrote {len(nodes)} nodes for {len(pslg.vertices)} PSLG vertices, normalised '
                           f'x [{low[0]:.4g}, {high[0]:.4g}], y [{low[1]:.4g}, {high[1]:.4g}] (the window is [0, 1] '
                           f'along its longest side); gmsh says: {gmsh_errors(completed)}') from None


def gmsh_errors(completed) -> str:
    """gmsh's 'Error' lines of a finished run (the last 5 output lines when there are none), joined by ' | ', with a
    hint when it did not start for want of a system library."""
    text = _said(completed)
    hint = _library_hint(text)
    return f'{text}. gmsh was found but does not start: the {hint}' if hint else text


def _said(completed) -> str:
    lines = [line.strip() for line in f'{completed.stdout or ""}\n{completed.stderr or ""}'.splitlines() if line.strip()]
    errors = [line for line in lines if 'error' in line.lower()]
    return ' | '.join((errors or lines)[-5:]) or '(no output)'


def _frame(window) -> tuple:
    """(origin (2,), scale) of the normalised coordinates (window corner 0, longest side 1)."""
    x0, y0, x1, y1 = window
    return np.array([x0, y0], dtype=np.float64), max(x1 - x0, y1 - y0)


def write_size_view(path, window, size_field):
    """Gmsh view (scalar triangles ST) of h / scale on a regular window grid, quartered where a size ramp is finer than
    a cell (_refined_view_cells); one np.savetxt, %.17g: plain decimals that round-trip, never a numpy repr."""
    origin, scale = _frame(window)
    x0, y0, x1, y1 = window
    probe_x, probe_y = np.meshgrid(np.linspace(x0, x1, 129), np.linspace(y0, y1, 129), indexing='ij')
    smallest = float(size_field(np.column_stack([probe_x.ravel(), probe_y.ravel()])).min())
    spacing = max(smallest, scale / _VIEW_CELLS)
    n_x, n_y = (max(1, int(math.ceil((high - low) / spacing))) for low, high in ((x0, x1), (y0, y1)))
    grid_x, grid_y = np.meshgrid(np.linspace(x0, x1, n_x + 1), np.linspace(y0, y1, n_y + 1), indexing='ij')
    sizes = size_field(np.column_stack([grid_x.ravel(), grid_y.ravel()])).reshape(grid_x.shape)
    cell_i, cell_j = (index.ravel() for index in np.meshgrid(np.arange(n_x), np.arange(n_y), indexing='ij'))
    corner_index = ((cell_i, cell_j), (cell_i + 1, cell_j), (cell_i + 1, cell_j + 1), (cell_i, cell_j + 1))
    corners = np.stack([np.column_stack([grid_x[c], grid_y[c]]) for c in corner_index], axis=1)   # (cells, 4, 2)
    corner_sizes = np.stack([sizes[c] for c in corner_index], axis=1)                             # (cells, 4)
    corners, corner_sizes = _refined_view_cells(corners, corner_sizes, size_field)
    unit = (corners - origin) / scale
    corner_sizes = corner_sizes / scale
    triangles = []   # per cell the triangles (0, 1, 2) then (0, 2, 3): columns x0 y0 x1 y1 x2 y2 v0 v1 v2
    for triple in ((0, 1, 2), (0, 2, 3)):
        columns = [unit[:, k, axis] for k in triple for axis in (0, 1)] + [corner_sizes[:, k] for k in triple]
        triangles.append(np.column_stack(columns))
    rows = np.stack(triangles, axis=1).reshape(-1, 9)
    with open(path, 'w', encoding='ascii') as handle:
        handle.write('View "size" {\n')
        np.savetxt(handle, rows, fmt='ST(%.17g, %.17g, 0, %.17g, %.17g, 0, %.17g, %.17g, 0){%.17g, %.17g, %.17g};')
        handle.write('};\n')


def _refined_view_cells(corners, corner_sizes, size_field) -> tuple:
    """(corners (c, 4, 2) [m], corner sizes (c, 4) [m]) of the view cells (corners (0, 0), (1, 0), (1, 1), (0, 1)):
    a cell is quartered while it is wider than the smallest size at its corners and centre and the size varies over
    it by more than _VIEW_SIZE_RATIO (a uniform size needs no small cells); unrefined views are unchanged."""
    kept_corners, kept_sizes = [], []
    total = len(corners)
    for level in range(_VIEW_REFINE_LEVELS + 1):
        centre_sizes = size_field(corners.mean(axis=1))
        local = np.minimum(corner_sizes.min(axis=1), centre_sizes)
        varies = np.maximum(corner_sizes.max(axis=1), centre_sizes) > _VIEW_SIZE_RATIO * local
        width = np.maximum(corners[:, 1, 0] - corners[:, 0, 0], corners[:, 3, 1] - corners[:, 0, 1])
        split = (width > local) & varies if level < _VIEW_REFINE_LEVELS else np.zeros(len(width), dtype=bool)
        kept_corners.append(corners[~split])
        kept_sizes.append(corner_sizes[~split])
        if not split.any():
            break
        total += 3 * int(split.sum())
        if total > _VIEW_MAX_CELLS:
            raise RuntimeError(f'mesher gmsh: the size field needs more than {_VIEW_MAX_CELLS} background-view cells '
                               '(sizes far below the window size over a large area): raise h_min or refine less')
        low, high = corners[split, 0], corners[split, 2]
        middle = 0.5 * (low + high)
        quarters = []
        for (left, bottom), (right, top) in (((low, low), (middle, middle)), ((middle, low), (high, middle)),
                                             ((middle, middle), (high, high)), ((low, middle), (middle, high))):
            x_low, y_low, x_high, y_high = left[:, 0], bottom[:, 1], right[:, 0], top[:, 1]
            quarters.append(np.stack([np.column_stack([x_low, y_low]), np.column_stack([x_high, y_low]),
                                      np.column_stack([x_high, y_high]), np.column_stack([x_low, y_high])], axis=1))
        corners = np.concatenate(quarters)
        corner_sizes = size_field(corners.reshape(-1, 2)).reshape(-1, 4)
    return np.concatenate(kept_corners), np.concatenate(kept_sizes)


def write_geo(path, pslg, view_name):
    """Gmsh .geo of the PSLG: one Line per segment (tag = segment index + 1), the window loop as the surface, the
    other lines and lone points embedded, the size view as background mesh; window-side lines of pslg.periodic_axes
    get no interior nodes (Transfinite Curve = 2: the matched PSLG vertices are the side nodes)."""
    origin, scale = _frame(pslg.window)
    unit = (pslg.vertices - origin) / scale
    rows = ['// open_sol PSLG (fem/gmsh_io.py), coordinates normalised to the longest window side',
            'Mesh.MeshSizeExtendFromBoundary = 0;', 'Mesh.MeshSizeFromPoints = 0;', 'Mesh.MeshSizeFromCurvature = 0;',
            'Mesh.Algorithm = 6;', 'Mesh.ElementOrder = 1;', *PINNED_OUTPUT_OPTIONS]
    rows += [f'Point({index + 1}) = {{{geo_number(x)}, {geo_number(y)}, 0}};' for index, (x, y) in enumerate(unit)]
    rows += [f'Line({index + 1}) = {{{a + 1}, {b + 1}}};' for index, (a, b) in enumerate(pslg.segments)]
    on_window = [index for index, tags in enumerate(pslg.segment_tags) if _FACE_TAGS & set(tags)]
    rows.append(f"Curve Loop(1) = {{{', '.join(str(item) for item in _loop(pslg.segments, on_window))}}};")
    rows.append('Plane Surface(1) = {1};')
    periodic_faces = {f'{axis}_{side}' for axis in pslg.periodic_axes for side in ('lo', 'hi')}
    periodic_lines = [index + 1 for index, tags in enumerate(pslg.segment_tags) if periodic_faces & set(tags)]
    if periodic_lines:   # no Periodic Curve: its master / slave orientation rules differ between gmsh versions
        rows.append(f"Transfinite Curve{{{', '.join(str(tag) for tag in periodic_lines)}}} = 2;")
    embedded = sorted(set(range(len(pslg.segments))) - set(on_window))
    if embedded:
        rows.append(f"Curve{{{', '.join(str(index + 1) for index in embedded)}}} In Surface{{1}};")
    lone = sorted(set(range(len(pslg.vertices))) - set(pslg.segments.ravel().tolist()))
    if lone:
        rows.append(f"Point{{{', '.join(str(index + 1) for index in lone)}}} In Surface{{1}};")
    rows += [f'Merge "{view_name}";', 'Background Mesh View[0];']
    with open(path, 'w', encoding='ascii') as handle:
        handle.write('\n'.join(rows) + '\n')


def _loop(segments, members) -> list:
    """Signed line tags (+-(index + 1)) chaining the window segments into one closed loop."""
    at_vertex = {}
    for index in members:
        for vertex in segments[index]:
            at_vertex.setdefault(int(vertex), []).append(index)
    first = members[0]
    start, current = int(segments[first][0]), int(segments[first][1])
    loop, previous = [first + 1], first
    while current != start:
        following = next(index for index in at_vertex[current] if index != previous)
        forward = int(segments[following][0]) == current
        loop.append(following + 1 if forward else -(following + 1))
        current = int(segments[following][1] if forward else segments[following][0])
        previous = following
    return loop


def read_msh_blocks(path) -> tuple:
    """(node tags (n,), coordinates (n, 3), parametric, [(entity tag, element type, node tags (k, nodes))]) of a .msh
    4.1 ASCII file (2D and fem.gmsh3d): every block converted by one numpy parse, no Python loop per row; empty element
    blocks skipped. RuntimeError without $Nodes / $Elements."""
    with open(path, encoding='ascii', errors='replace') as handle:
        rows = [row.strip() for row in handle.read().split('\n')]
    if '$Nodes' not in rows or '$Elements' not in rows:
        raise RuntimeError('the .msh file has no $Nodes / $Elements section (no mesh was generated)')

    def block(start, count, dtype):
        return np.array(' '.join(rows[start:start + count]).split(), dtype=dtype).reshape(count, -1)

    position = rows.index('$Nodes') + 1
    n_blocks = int(rows[position].split()[0])
    position += 1
    tags, coordinates, parametric = [np.zeros(0, dtype=np.int64)], [np.zeros((0, 3))], False
    for _ in range(n_blocks):
        header = rows[position].split()
        count = int(header[3])
        parametric = parametric or bool(int(header[2]))
        position += 1
        if count:
            tags.append(block(position, count, np.int64).reshape(-1))
            coordinates.append(block(position + count, count, np.float64)[:, :3])
        position += 2 * count
    position = rows.index('$Elements') + 1
    n_blocks = int(rows[position].split()[0])
    position += 1
    blocks = []
    for _ in range(n_blocks):
        _, entity, element_type, count = (int(value) for value in rows[position].split())
        position += 1
        if count:
            blocks.append((entity, element_type, block(position, count, np.int64)[:, 1:]))
        position += count
    return np.concatenate(tags), np.concatenate(coordinates), parametric, blocks


def read_msh_entities(path) -> tuple:
    """({point: place}, {curve: end points}, {surface: curves}, {volume: surfaces}) of the $Entities of a .msh 4.1 ASCII
    file: the drawing's own faces and lines, tags with gmsh's signs."""
    with open(path, encoding='ascii', errors='replace') as handle:
        rows = iter(handle.read().split('$Entities', 1)[-1].split('$EndEntities', 1)[0].strip().split('\n'))
    counts = [int(value) for value in next(rows).split()]
    points = {}
    for _ in range(counts[0]):
        row = next(rows).split()
        points[int(row[0])] = np.array([float(value) for value in row[1:4]])
    parts = []
    for count in counts[1:]:                                    # tag, box (6), names, borders, each after their number
        bounds = {}
        for _ in range(count):
            row = next(rows).split()
            start = 8 + int(row[7])
            bounds[int(row[0])] = [int(value) for value in row[start + 1:start + 1 + int(row[start])]]
        parts.append(bounds)
    return points, *parts


def node_index(tags) -> np.ndarray:
    """Lookup node tag -> row of the coordinates (-1 for unused tags)."""
    index_of = np.full(int(tags.max()) + 1 if tags.size else 1, -1, dtype=np.int64)
    index_of[tags] = np.arange(len(tags))
    return index_of


def read_msh(path) -> tuple:
    """(nodes (n, 2), triangles (m, 3) node indices, [(entity tag, (k, 2) line node pairs)]) of a .msh 4.1 ASCII file;
    6-node triangles / 3-node lines give their corner nodes."""
    tags, coordinates, _, blocks = read_msh_blocks(path)
    index_of = node_index(tags)
    triangles = [nodes[:, :3] for _, kind, nodes in blocks if kind in _TRIANGLE_TYPES]
    line_blocks = [(entity, index_of[nodes[:, :2]]) for entity, kind, nodes in blocks if kind in _LINE_TYPES]
    triangles = np.concatenate(triangles) if triangles else np.zeros((0, 3), dtype=np.int64)
    return coordinates[:, :2], index_of[triangles], line_blocks


def _raw_mesh(pslg, unit_nodes, triangles, line_blocks) -> RawMesh:
    """RawMesh with the PSLG vertices first (exact coordinates), nodes on curved lines projected onto their curve."""
    from scipy.spatial import cKDTree

    origin, scale = _frame(pslg.window)
    nodes = unit_nodes * scale + origin
    distance, nearest = cKDTree(nodes).query(pslg.vertices)
    tolerance = 1e3 * MERGE_TOLERANCE * scale
    if not (distance <= tolerance).all():
        raise RuntimeError(f'mesher gmsh: {int((distance > tolerance).sum())} PSLG vertices are missing in the mesh')
    shared, counts = np.unique(nearest, return_counts=True)
    if (counts > 1).any():
        merged = [int(vertex) for vertex in np.flatnonzero(np.isin(nearest, shared[counts > 1]))[:6]]
        raise RuntimeError(f'mesher gmsh: gmsh merged PSLG vertices onto one node ({int((counts > 1).sum())} nodes, '
                           f'e.g. vertices {merged} at {pslg.vertices[merged[0]].tolist()}): vertices closer than '
                           "gmsh's geometry tolerance; refine the geometry or use the built-in mesher")
    order = np.concatenate([nearest, np.setdiff1d(np.arange(len(nodes)), nearest)])
    new_index = np.empty(len(nodes), dtype=np.int64)
    new_index[order] = np.arange(len(nodes))
    points = nodes[order]
    points[:len(pslg.vertices)] = pslg.vertices
    edges, segment_of = [], []
    for entity, pairs in line_blocks:
        if 1 <= entity <= len(pslg.segments):
            edges.append(new_index[pairs])
            segment_of.append(np.full(len(pairs), entity - 1, dtype=np.int64))
    edges = np.concatenate(edges) if edges else np.zeros((0, 2), dtype=np.int64)
    segment_of = np.concatenate(segment_of) if segment_of else np.zeros(0, dtype=np.int64)
    curve_of = pslg.segment_curve[segment_of]
    for curve_index in np.unique(curve_of[curve_of >= 0]):
        movable = np.setdiff1d(np.unique(edges[curve_of == curve_index]), np.arange(len(pslg.vertices)))
        points[movable] = pslg.curves[curve_index].project(points[movable])
    x0, y0, x1, y1 = pslg.window
    snap = MERGE_TOLERANCE * scale
    for axis, (low, high) in enumerate(((x0, x1), (y0, y1))):
        points[np.abs(points[:, axis] - low) <= snap, axis] = low
        points[np.abs(points[:, axis] - high) <= snap, axis] = high
    return RawMesh(points=points, triangles=new_index[triangles].astype(np.int32),
                   constraint_edges=edges.astype(np.int32), constraint_segment=segment_of.astype(np.int32), rounds=0)
