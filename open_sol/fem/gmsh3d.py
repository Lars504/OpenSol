"""Optional gmsh tetrahedral mesher: primitive solids (box, sphere, cylinder along any axis, polygon / arc prisms
along any axis, tapered included), imported STEP / IGES / BREP volumes and zero-thickness planar sheets fragmented with
the meshed box (window + PML shell) so interfaces conform, only the fragments inside the box kept, written as an
OpenCASCADE .geo in normalised coordinates, `gmsh -3` run as an external process (never imported, linked or vendored,
as fem.gmsh_io), the .msh 4.1 ASCII tetrahedra read back into a TetrahedronMesh. Host numpy."""
# Clipping: every volume is fragmented at once, gmsh meshes and saves them all (Mesh.SaveAll), and open_sol keeps the
# volume entities whose tetrahedron centroids lie mostly inside the box (_inside_fragments); the kept volume must equal
# the box volume. Never select inside gmsh: a per-solid BooleanIntersection with a box copy and a Volume In
# BoundingBox physical group both left the outside parts of the Mie eighth model's sphere in the mesh (nodes below
# x = 0). gmsh can report a .geo error and still exit 0, with an empty .msh or a mesh of the rows before the error (a
# MathEval string over 1024 characters: 'String too long', no size fields): any 'Error' line fails the run, quoted
# (gmsh_io.gmsh_errors), and MathEval texts stay below GEO_STRING_MAX; a failed selection also prints what gmsh wrote
# (_layout_text). Every .geo pins the output options a user gmsh option file could change
# (gmsh_io.PINNED_OUTPUT_OPTIONS).
# Sizes: Mesh.MeshSizeMax = h_max, Ball / Box (cylinders: MathEval) background fields give each sized solid its size
# inside (linear transition outside: over (h_max - size) / (growth - 1), else `transition`), one MathEval field per
# box edge / cylinder rim of a solid with an edge_size (edge_size + (growth - 1) x distance, clipped by MeshSizeMax; analytic
# distances, so no Distance-field sampling option that changed name between gmsh versions), Mesh.MeshSizeFromCurvature
# resolves curved surfaces (2 pi / curvature_factor elements per 2 pi, default CURVATURE_ELEMENTS), gmsh's own
# Optimize pass removes slivers (Netgen optimisation off: it doubled the gmsh time for a 1 % quantile 0.17 -> 0.20
# gain). Regions: centroid tags (centroids clamped into the window) of `region_of` (default
# fem.mesh3d.region_tags of the solids); a gmsh volume entity whose tags agree on at least mesh3d.ENTITY_MAJORITY of
# its elements takes that tag throughout (no misread faceting slivers at curved interfaces), except where the others are
# an object of their own (TetrahedronMesh.by_entity_majority); the mesh keeps the entities. The window box is its own
# fragment when a PML shell exists, so the window faces are mesh faces. The shell is one volume: a solid that ends at
# the window has no faces in it and is continued by the tags of its elements. Periodic axes (Bloch cells): after the
# fragmenting every surface on the hi side of the box is made the translated image of the lo-side surface with the same
# bounding box (`Periodic Surface ... Translate`, gmsh tutorial t18; a slanted cell: also shifted along x, the
# y faces cut at the fold), so gmsh copies the lo-side surface mesh and fem.mesh3d.periodic_node_partners pairs every
# node; a lo surface without a hi image (geometry not periodic) leaves the sides unmatched and the pairing raises.
# Composite sizes (D1): a SizedRegion is a field tree over its solids' fields (union Min, intersection Max, difference
# Max(base, inverted subtracted)); an inverted solid is size outside it, size + slope x depth inside (Min of one
# MathEval per face), and faces of a subtracted solid at / beyond the base's bounding box are left out of the depth (a
# hole through a film is no hole surface at the film's top and bottom). SizedRegion.sizes is the numpy twin.
# Surface sizes (D3b): a sized surface is Max(region tree with exact outside ramps (MathEval, no Box / Ball / Cylinder
# field), inverted tree) = size + slope x |distance to the region's surface| (CSG min / max of the primitives' analytic
# distances: exact for one primitive, a bound near inner faces of a composite); SizedRegion.surface_sizes is the twin.
# Sized cylinders (whole solids and region leaves) are MathEval ramps size + slope x exact outside distance, never
# gmsh's Cylinder field: it steps from VIn to VOut at the surface (no Thickness), unlike the estimate's ramp.
# Size points: up to SIZE_VIEW_MIN_POINTS each is a Ball field of radius 0 (size + ramp, as a sized solid); more (the
# adaptive refinement levels: one per node of the marked elements) become ONE background view instead, since gmsh
# evaluates a Min of N fields at every size query (O(N) per query, minutes at ~1e4 points): the size function
# min(h_max, min_i size_i + slope_i x distance_i) (the Balls' own ramp) sampled at the Delaunay tetrahedra (scipy, QJ)
# of the points plus a lattice of spacing h_max over the box, written into the .geo as an inline 'View' of SS
# elements and read by a PostView field (ViewIndex 0: the only view; linear inside its tetrahedra). The .geo text
# stays the whole input (one file, the caches key on it); size_density.size_point_function stays the numpy twin.
# Disk cache (D4): the raw `read_msh_tetrahedra` arrays (normalised coordinates, before clipping / snapping) are kept as
# .npz per sha256 of (format, gmsh path / size / mtime, .geo text) in OPEN_SOL_MESH_CACHE ('' = off), unset = the
# local_data/mesh_cache (default_mesh_cache_folder, at most MESH_CACHE_MAX_BYTES); off inside the self-tests
# (default_disk_cache_off) and the profilers (they set OPEN_SOL_MESH_CACHE '').
# Prisms: a Ruled ThruSections between the bottom and top loops (lines, quarter Ellipse arcs, Circle arcs below 180 deg
# (gmsh takes the shorter way round; arcs of equal angle at both ends give an exact cylinder / cone); points, curves
# and loops on new tags: newp / newc / newcl, never fixed tags that a primitive's own sub-entities may hold), exact for
# linear tapers (mitred polygon vertices, circle / ellipse semi-axes and rounded corners shrink linearly); sized over
# their bounding box (Box field, the twins read Solid.bounds), no edge sizes. Cylinders along x / y are the z cylinder
# in the FRAME_AXES frame (texts and twins permute the axes; axis z writes the same .geo as before).
# Sheets (fem.sheets3d): a Plane Surface per sheet in the BooleanFragments tool list (Surface{sheets[]}), so the
# volumes' faces conform to it; nodes near its plane are snapped onto it (_clipped_mesh) and sheets3d.sheet_faces
# finds its faces and refuses (RuntimeError) a sheet the faces do not cover.
# CAD imports (CadImport): ShapeFromFile, Dilate / Translate into the normalised frame, fragmented with the rest. gmsh
# keeps no parent map in .geo, so each imported volume also gets an untouched Duplicata CAD_COPY_SHIFT x (k + 1) box
# sides along +x (meshed in the same run, dropped as outside the box): _split_cad_copies splits them off and
# _cad_membership classifies each kept fragment by locating its largest tetrahedra in the shifted copy's mesh (fragments
# conform to every CAD surface, so a fragment is wholly inside or outside a volume) -> TetrahedronMesh.cad_volumes. The
# .geo carries each file's size and mtime in a comment, so the caches key on the file too; cad_volume_bounds (one
# `gmsh -0` run, kept per file stat) gives the volume count and boxes in file units.
# The model geometry export is model.tetrahedral_meshing.
import contextlib
import contextvars
import hashlib
import os
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import reduce

import numpy as np

from .gmsh_io import (GMSH_ENVIRONMENT, GMSH_TIMEOUT, PINNED_OUTPUT_OPTIONS, find_gmsh, geo_number, gmsh_errors,
                      node_index, read_msh_blocks)
from .mesh import PERIODIC_CAUSE
from .mesh3d import OUTER_FACES_3D, PLANE_TOLERANCE, build_tetrahedron_mesh, region_tags, span_adjugate
from .sheets3d import SHEET_PLANE_AXES, sheet_faces

SOLID_KINDS = ('box', 'sphere', 'cylinder', 'prism')
FRAME_AXES = {2: (0, 1, 2), 0: (1, 2, 0), 1: (0, 2, 1)}   # axis -> model axes of (first, second, along): the in-plane
                                                          # axes of model.geometry.plane_axes, then the axis
PRISM_ARC_SAMPLES = 16    # points per quarter arc of the prism numpy twins (contains, bounds)
_LOFT_LAYERS = 8          # layers of a tapered wall at least (wall_pieces: 1 / radius^2 changes along it)
_LOFT_MAX_SAMPLES = 2000  # points per radian of a slender ellipse's arc at most
CURVATURE_ELEMENTS = 16   # elements per 2 pi of surface curvature
GMSH_CACHE_SIZE = 4       # gmsh results kept per (executable, .geo text): a rebuild of the same mesh skips gmsh
_TETRAHEDRON_TYPE = 4     # msh element type of the 4-node tetrahedron
_FIRST_SOLID_TAG = 10
_EXTENT_SLACK = 1e-6      # x the longest box side: centroid inside test, nodes beyond the box by more are an error
_VOLUME_RTOL = 1e-6       # kept tetrahedra volume vs the box volume (planar box faces: exact up to rounding)
_BOX_EDGE_AXES = ((0, 1, 2), (1, 0, 2), (2, 0, 1))   # (axis along the edge, the two axes fixing it)
GEO_STRING_MAX = 1000     # characters per quoted .geo string (gmsh's lexer buffer is 1024: 'String too long')
REGION_KINDS = ('solid', 'union', 'intersection', 'difference')
_CLIP_RTOL = 1e-9         # x the base's longest side: a subtracted face this close to the base's box side is no hole face
MESH_CACHE_ENVIRONMENT = 'OPEN_SOL_MESH_CACHE'   # folder of the on-disk gmsh cache; '' = off, unset = the default
                                                 # folder (default_mesh_cache_folder; off inside the self-tests)
MESH_CACHE_MAX_BYTES = 2 * 1024 ** 3              # oldest cache files (by mtime) removed above this total
_MESH_CACHE_FORMAT = 1    # bump when the cached arrays change meaning
_MESH_CACHE_PREFIX = 'gmsh3d_'
SIZE_VIEW_MIN_POINTS = 64   # more active size points than this: one PostView background field instead of Balls
CAD_EXTENSIONS = ('.step', '.stp', '.iges', '.igs', '.brep', '.brp')   # CadImport files gmsh's OpenCASCADE reads
CAD_COPY_SHIFT = 100.0    # box sides (normalised x) between the classifier copies of the CAD volumes (_cad_rows)
CAD_SAMPLES = 24          # largest tetrahedra per gmsh fragment tested against each CAD volume (_cad_membership)
_ARC_RTOL = 1e-6          # radii of the two ends of a circle arc of another angle, relative
_CIRCLE_RTOL = 1e-12      # quarter-arc radii this close: a Circle, else an Ellipse (_prism_rows)


@dataclass(frozen=True)
class Solid:
    """Primitive of a gmsh tetrahedral mesh: 'box' values (x0, y0, z0, x1, y1, z1), 'sphere' (cx, cy, cz, r),
    'cylinder' (c_first, c_second, start, r, length) along axis (2: (cx, cy, z0, r, height) along +z; in-plane axes
    FRAME_AXES), 'prism' (start, end) along axis with loops = (bottom, top) closed sections at start / end in the
    in-plane axes, each ((vertex (u, v), centre (u, v) | None), ...): segment i runs from vertex i to vertex i + 1, a
    line or (centre given) an arc: a quarter of a circle or ellipse (vertex - centre perpendicular to next vertex -
    centre) or a circle arc of any angle below 180 deg (both equally long; the shorter way round),
    bottom and top segment for segment (a ruled loft, exact for linear tapers). size = element size inside (prism: over
    its bounding box), edge_size = along its edges (box: 12 edges, cylinder: 2 rims, sphere / prism: none) [m] (0: the
    mesh h_max)."""
    name: str
    kind: str
    values: tuple
    size: float = 0.0
    edge_size: float = 0.0
    axis: int = 2
    loops: tuple = ()

    def __post_init__(self):
        expected = {'box': 6, 'sphere': 4, 'cylinder': 5, 'prism': 2}.get(self.kind)
        if expected is None:
            raise ValueError(f"Solid kind must be one of {', '.join(SOLID_KINDS)}, got {self.kind!r}")
        if len(self.values) != expected:
            raise ValueError(f'Solid {self.name!r} ({self.kind}) needs {expected} values, got {len(self.values)}')
        if self.axis not in FRAME_AXES or (self.kind in ('box', 'sphere') and self.axis != 2):
            raise ValueError(f'Solid {self.name!r} ({self.kind}): axis must be 0, 1 or 2 (box / sphere: 2), got '
                             f'{self.axis!r}')
        if (self.kind == 'prism') != bool(self.loops):
            raise ValueError(f"Solid {self.name!r}: loops belong to kind 'prism' only")
        if self.kind == 'prism':
            _check_loops(self.name, self.loops)
            if not self.values[1] > self.values[0]:
                raise ValueError(f'Solid {self.name!r}: prism end {self.values[1]!r} must exceed its start '
                                 f'{self.values[0]!r}')

    def local(self, points) -> np.ndarray:
        """Points (..., 3) [m] in this solid's frame (first, second, along its axis)."""
        return np.asarray(points, dtype=np.float64)[..., list(FRAME_AXES[self.axis])]

    def contains(self, points) -> np.ndarray:
        """Bool per point (n, 3) [m] inside the solid (closed)."""
        points = np.asarray(points, dtype=np.float64)
        if self.kind == 'box':
            low, high = np.array(self.values[:3]), np.array(self.values[3:])
            return ((points >= low) & (points <= high)).all(axis=-1)
        if self.kind == 'sphere':
            return np.linalg.norm(points - np.array(self.values[:3]), axis=-1) <= self.values[3]
        local = self.local(points)
        if self.kind == 'prism':
            return _prism_contains(self, local)
        c_first, c_second, start, radius, length = self.values
        radial = np.hypot(local[..., 0] - c_first, local[..., 1] - c_second)
        return (radial <= radius) & (local[..., 2] >= start) & (local[..., 2] <= start + length)

    def edge_distance(self, points) -> np.ndarray:
        """Distance [m] of points (..., 3) to the nearest edge of the solid (inf for a sphere or prism: no gmsh
        edge sizes)."""
        points = np.asarray(points, dtype=np.float64)
        if self.kind in ('sphere', 'prism'):
            return np.full(points.shape[:-1], np.inf)
        if self.kind == 'cylinder':
            local = self.local(points)
            c_first, c_second, start, radius, length = self.values
            radial = np.hypot(local[..., 0] - c_first, local[..., 1] - c_second) - radius
            return np.minimum(*(np.hypot(radial, local[..., 2] - rim) for rim in (start, start + length)))
        low, high = np.array(self.values[:3]), np.array(self.values[3:])
        distance = np.full(points.shape[:-1], np.inf)
        for along, first, second in _BOX_EDGE_AXES:
            outside = np.maximum(np.maximum(low[along] - points[..., along], points[..., along] - high[along]), 0.0)
            for first_value in (low[first], high[first]):
                for second_value in (low[second], high[second]):
                    np.minimum(distance, np.sqrt(outside ** 2 + (points[..., first] - first_value) ** 2
                                                 + (points[..., second] - second_value) ** 2), out=distance)
        return distance

    def bounds(self) -> tuple:
        """(low (3,), high (3,)) [m] bounding box of the solid (prism: of its sampled sections)."""
        if self.kind == 'box':
            return np.array(self.values[:3], dtype=np.float64), np.array(self.values[3:], dtype=np.float64)
        if self.kind == 'sphere':
            centre, radius = np.array(self.values[:3], dtype=np.float64), self.values[3]
            return centre - radius, centre + radius
        if self.kind == 'prism':
            samples = np.concatenate([loop_samples(loop) for loop in self.loops])
            local_low = np.array([*samples.min(axis=0), self.values[0]])
            local_high = np.array([*samples.max(axis=0), self.values[1]])
        else:
            c_first, c_second, start, radius, length = self.values
            local_low = np.array([c_first - radius, c_second - radius, start])
            local_high = np.array([c_first + radius, c_second + radius, start + length])
        low, high = np.empty(3), np.empty(3)
        low[list(FRAME_AXES[self.axis])], high[list(FRAME_AXES[self.axis])] = local_low, local_high
        return low, high

    def faces(self) -> list:
        """(axis, side 0 low / 1 high, coordinate [m]) per depth term, None for the curved side (box 6 planes, cylinder
        side + 2 ends, sphere its surface, prism the 6 planes of its bounding box); the order of _depth_texts."""
        if self.kind == 'box':
            return [(axis, side, self.values[3 * side + axis]) for axis in range(3) for side in (0, 1)]
        if self.kind == 'sphere':
            return [None]
        if self.kind == 'prism':
            low, high = self.bounds()
            return [(axis, side, float((low, high)[side][axis])) for axis in range(3) for side in (0, 1)]
        start, length = self.values[2], self.values[4]
        return [None, (self.axis, 0, start), (self.axis, 1, start + length)]

    def depth(self, points, clip=None) -> np.ndarray:
        """Depth [m] of points (..., 3) below the nearest face (negative outside); clip (low, high) leaves out the faces
        at / beyond that box side (inf when none is left)."""
        points = np.asarray(points, dtype=np.float64)
        depth = np.full(points.shape[:-1], np.inf)
        for face, kept in zip(self.faces(), _kept_faces(self, clip)):
            if not kept:
                continue
            if face is not None:
                axis, side, coordinate = face
                term = points[..., axis] - coordinate if side == 0 else coordinate - points[..., axis]
            elif self.kind == 'sphere':
                term = self.values[3] - np.linalg.norm(points - np.array(self.values[:3]), axis=-1)
            else:
                local = self.local(points)
                term = self.values[3] - np.hypot(local[..., 0] - self.values[0], local[..., 1] - self.values[1])
            np.minimum(depth, term, out=depth)
        return depth


def model_point(axis, first, second, along) -> tuple:
    """(x, y, z) of a point given in the frame of extrusion axis 0 / 1 / 2 (FRAME_AXES: in-plane first, second, then
    along the axis)."""
    point = [0.0, 0.0, 0.0]
    for model_axis, value in zip(FRAME_AXES[axis], (first, second, along)):
        point[model_axis] = float(value)
    return tuple(point)


def _check_loops(name, loops):
    """ValueError unless a prism's (bottom, top) loops have >= 3 matching segments (centre on the same ones) and each
    arc is a quarter arc (vertex offsets from the centre perpendicular, both non-zero) or a circle arc below 180 deg, of
    equal angles in both loops."""
    if len(loops) != 2 or len(loops[0]) != len(loops[1]) or len(loops[0]) < 3:
        raise ValueError(f'Solid {name!r}: a prism needs (bottom, top) loops of equally many (>= 3) segments')
    angles = []
    for loop in loops:
        for index, (vertex, centre) in enumerate(loop):
            if centre is None:
                continue
            first, second = _arc_radii(loop, index)
            lengths = np.hypot(*first), np.hypot(*second)
            angles.append(_arc_angle(first, second))
            if not min(lengths) > 0.0 or (angles[-1] != 0.5 * np.pi and (
                    abs(lengths[0] - lengths[1]) > _ARC_RTOL * max(lengths) or not 0.0 < angles[-1] < np.pi)):
                raise ValueError(f'Solid {name!r}: segment {index} is no arc: its ends are neither perpendicular radii '
                                 'of its centre nor equally far from it at less than 180 deg')
    if [centre is None for _, centre in loops[0]] != [centre is None for _, centre in loops[1]]:
        raise ValueError(f'Solid {name!r}: the bottom and top loops differ in which segments are arcs')
    half = len(angles) // 2
    if not all(abs(first - second) <= 1e-6 for first, second in zip(angles[:half], angles[half:])):
        raise ValueError(f'Solid {name!r}: an arc has different angles in the bottom and top loops')


def _arc_radii(loop, index) -> tuple:
    """Float64 vectors from the centre of arc segment `index` of a prism loop to its start and its end."""
    vertex, centre = loop[index]
    following = loop[(index + 1) % len(loop)][0]
    return np.subtract(vertex, centre, dtype=np.float64), np.subtract(following, centre, dtype=np.float64)


def _arc_angle(first, second) -> float:
    """Angle [rad] of an arc between its _arc_radii (pi / 2 exactly for a quarter arc)."""
    along = first @ second
    if abs(along) <= 1e-9 * max(first @ first, second @ second):
        return 0.5 * np.pi
    return float(np.arctan2(abs(first[0] * second[1] - first[1] * second[0]), along))


def loop_samples(loop) -> np.ndarray:
    """Float64 (k, 2) open polyline of a prism loop: each line's start vertex, each quarter arc at PRISM_ARC_SAMPLES
    points c + a cos t + b sin t (t uniform in [0, pi / 2), a / b = the radii to its ends: the eccentric angle, as the
    OpenCASCADE arc parameter, so bottom and top samples correspond on the ruled loft), a circle arc of another angle at
    the same spacing."""
    parts = []
    angles = np.linspace(0.0, 0.5 * np.pi, PRISM_ARC_SAMPLES + 1)[:-1, None]
    for index, (vertex, centre) in enumerate(loop):
        vertex = np.asarray(vertex, dtype=np.float64)
        if centre is None:
            parts.append(vertex[None, :])
            continue
        centre = np.asarray(centre, dtype=np.float64)
        following = np.asarray(loop[(index + 1) % len(loop)][0], dtype=np.float64)
        angle = _arc_angle(vertex - centre, following - centre)
        if angle != 0.5 * np.pi:
            count = max(2, int(np.ceil(PRISM_ARC_SAMPLES * angle / (0.5 * np.pi) - 1e-4)))
            t = (np.arange(count) * angle / count)[:, None]
            parts.append(centre + ((vertex - centre) * np.sin(angle - t) + (following - centre) * np.sin(t))
                         / np.sin(angle))
            continue
        parts.append(centre + (vertex - centre) * np.cos(angles) + (following - centre) * np.sin(angles))
    return np.concatenate(parts)


def wall_pieces(solids, curvature_factor, h_min, spacing, low, high) -> tuple:
    """(points (n, 3), areas (n,), element sizes (n,) along the outline, (n,) up the wall, edge lengths (n,) up the wall
    where a curved piece meets a flat one) [m, m^2] of the walls that
    Mesh.MeshSizeFromCurvature refines, in pieces of about `spacing`, prisms and cylinders cut at the box low .. high
    along their axis: curvature_factor x the radius of curvature, floored at h_min; a flat piece has its own length
    along the outline and no size (inf) up. The rims of the end faces count as one more row of elements each. Copies
    of one solid (arrays) share one outline."""
    outlines, parts = {}, []
    resolution = 1e-9 * float(np.max(np.subtract(high, low)))
    for solid in solids:
        if solid.kind == 'box':
            continue
        if solid.kind == 'sphere':
            origin, ends, loops = np.array(solid.values[:3]), (), (solid.values[3],)
            key = loops
        else:
            loops, ends = solid.loops, solid.values
            if solid.kind == 'cylinder':
                *centre, start, radius, length = solid.values
                quarters = ((radius, 0.0), (0.0, radius), (-radius, 0.0), (0.0, -radius))
                loops = (tuple((np.add(centre, quarter), centre) for quarter in quarters),) * 2
                ends = (start, start + length)
            origin = np.array([*loops[0][0][0], 0.0])
            vertices = [point - origin[:2] for loop in loops for segment in loop for point in segment
                        if point is not None]
            key = (solid.kind, solid.axis, len(loops[0]), *ends,
                   *np.round(np.concatenate(vertices) / resolution).tolist())
        if key not in outlines:
            outlines[key] = (_sphere_pieces(*loops, spacing) if solid.kind == 'sphere' else _loft_pieces(
                loops, origin[:2], ends, spacing, *(float(side[solid.axis]) for side in (low, high))))
        points, *measures = outlines[key]
        points = points + origin
        if solid.kind != 'sphere':
            points = points[:, np.argsort(FRAME_AXES[solid.axis])]
        parts.append((points, *measures))
    if not parts:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0)
    points, areas, along, up, ends, arcs, curved, rims = (np.concatenate(columns) for columns in zip(*parts))
    factor = np.where(curved, curvature_factor, 1.0)
    floor = np.where(curved, h_min, 0.0)   # a chord is an element edge however short
    areas = areas * np.where(rims, np.maximum(factor * along, floor), 1.0)   # a rim: one row as wide as its elements
    # an arc shorter than its curvature size is one element edge
    return points, areas, np.minimum(np.maximum(factor * along, floor), arcs), np.maximum(factor * up, floor), ends


def _sphere_pieces(radius, spacing) -> tuple:
    """_loft_pieces of a sphere about the origin."""
    count = max(4, int(np.ceil(np.pi * radius / spacing)))
    polar, turn = np.meshgrid((np.arange(count) + 0.5) * np.pi / count, (np.arange(2 * count) + 0.5) * np.pi / count)
    polar, turn = polar.ravel(), turn.ravel()
    points = radius * np.column_stack([np.sin(polar) * np.cos(turn), np.sin(polar) * np.sin(turn), np.cos(polar)])
    radii = np.full(len(points), radius)
    return points, (radius * np.pi / count) ** 2 * np.sin(polar), radii, radii, np.zeros(len(points)), np.full(
        len(points), np.inf), np.ones(len(points), dtype=bool), np.zeros(len(points), dtype=bool)


def _loft_pieces(loops, origin, ends, spacing, low, high) -> tuple:
    """(points (n, 3) about `origin`, areas (a rim: its length), radii of curvature or chord lengths along, .. up (inf:
    flat), edge lengths to flat neighbours, lengths of the whole arc, bool curved, bool rim) of the walls between the
    two loops of a prism (Solid) and of its rims, cut at low .. high along the axis."""
    start, end = ends
    bottom, top = max(start, low), min(end, high)
    if not top > bottom:
        return np.zeros((0, 3)), *(np.zeros(0) for _ in range(5)), np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    straight = loops[0] is loops[1] or loops[0] == loops[1]
    layers = max(int(np.ceil((top - bottom) / spacing)), 1 if straight else _LOFT_LAYERS)
    heights = np.array([bottom, *(bottom + (np.arange(layers) + 0.5) * (top - bottom) / layers), top])
    steps = np.array([0.0, *[(top - bottom) / layers] * layers, 0.0])[:, None]
    fraction = ((heights - start) / (end - start))[:, None, None]
    parts = []
    for index, (_, centre) in enumerate(loops[0]):
        if centre is None:
            chords = [np.array([loop[index][0], loop[(index + 1) % len(loop)][0]]) - origin for loop in loops]
            points = np.stack([chord.mean(axis=0) for chord in chords])[:, None]
            tangents = np.stack([chord[1] - chord[0] for chord in chords])[:, None]
            step = 1.0
        else:
            radii = [_arc_radii(loop, index) for loop in loops]
            angle = _arc_angle(*radii[0])
            # P = c + first cos t + second sin t, t = 0 .. angle
            frames = np.stack([(first, (second - first * np.cos(angle)) / np.sin(angle)) for first, second in radii])
            lengths = np.hypot(*np.moveaxis(frames, 2, 0))
            count = int(np.ceil(angle * max(lengths.max() / spacing, min(
                2.0 * (lengths.max(axis=1) / lengths.min(axis=1)).max(), _LOFT_MAX_SAMPLES))))
            step = angle / count
            t = (np.arange(count) + 0.5) * step
            points = np.stack([np.subtract(loop[index][1], origin) + np.column_stack([np.cos(t), np.sin(t)]) @ frame
                               for loop, frame in zip(loops, frames)])
            tangents = np.stack([np.column_stack([-np.sin(t), np.cos(t)]) @ frame for frame in frames])
            frames = frames[0] + fraction[..., None] * (frames[1] - frames[0])
        lean = (points[1] - points[0]) / (end - start)
        at = points[0] + fraction * (points[1] - points[0])
        tangents = tangents[0] + fraction * (tangents[1] - tangents[0])
        speed = np.hypot(tangents[..., 0], tangents[..., 1])
        slant = np.hypot(speed, tangents[..., 0] * lean[:, 1] - tangents[..., 1] * lean[:, 0])   # area / (dt dz)
        rim = np.zeros(speed.shape, dtype=bool)
        rim[[0, -1]] = True
        if centre is None:
            along, up = speed, np.where(rim, speed, np.inf)
        else:   # a leaning wall is curved less than its section, its rim is not
            turning = np.abs(frames[..., 0, 0] * frames[..., 1, 1] - frames[..., 0, 1] * frames[..., 1, 0])
            along = up = speed ** 3 / turning * np.where(rim, 1.0, slant / speed)
        areas = np.where(rim, speed, slant * steps) * step
        edges = np.zeros(speed.shape)
        whole = np.broadcast_to(speed.sum(axis=1, keepdims=True) * step if centre is not None else np.inf, speed.shape)
        if centre is not None:
            segments = loops[0]
            edges[:, 0] += steps[:, 0] * (segments[index - 1][1] is None)
            edges[:, -1] += steps[:, 0] * (segments[(index + 1) % len(segments)][1] is None)
        parts.append((np.concatenate([at, np.broadcast_to(heights[:, None, None], (*at.shape[:2], 1))],
                                     axis=2).reshape(-1, 3), areas.ravel(), along.ravel(), up.ravel(), edges.ravel(),
                      whole.ravel(),
                      np.full(areas.size, centre is not None), rim.ravel()))
    return tuple(np.concatenate(columns) for columns in zip(*parts))


def _prism_contains(solid, local) -> np.ndarray:
    """Bool per point (local frame (..., 3)) inside a prism: within [start, end] along the axis and inside (even-odd)
    the section interpolated linearly between the bottom and top samples at its height (the ruled loft)."""
    start, end = solid.values
    bottom, top = (loop_samples(loop) for loop in solid.loops)
    fraction = (local[..., 2] - start) / (end - start)
    inside = (fraction >= 0.0) & (fraction <= 1.0)
    crossings = np.zeros(local.shape[:-1], dtype=bool)
    u, v = local[..., 0], local[..., 1]
    for index in range(len(bottom)):
        following = (index + 1) % len(bottom)
        start_u = bottom[index, 0] + fraction * (top[index, 0] - bottom[index, 0])
        start_v = bottom[index, 1] + fraction * (top[index, 1] - bottom[index, 1])
        end_u = bottom[following, 0] + fraction * (top[following, 0] - bottom[following, 0])
        end_v = bottom[following, 1] + fraction * (top[following, 1] - bottom[following, 1])
        straddles = (v < start_v) != (v < end_v)
        rise = np.where(straddles, end_v - start_v, 1.0)
        crossings ^= straddles & (u < start_u + (v - start_v) * (end_u - start_u) / rise)
    return inside & crossings


def _kept_faces(solid, clip) -> list:
    """Bool per Solid.faces entry: False for a plane at / beyond the clip box side it faces (no surface of the region
    the solid is subtracted from), True for the curved side and without a clip."""
    faces = solid.faces()
    if clip is None:
        return [True] * len(faces)
    low, high = (np.asarray(corner, dtype=np.float64) for corner in clip)
    slack = _CLIP_RTOL * float(np.max(high - low))
    return [face is None or (face[2] > low[face[0]] + slack if face[1] == 0 else face[2] < high[face[0]] - slack)
            for face in faces]


def _outside_distance(solid, points) -> np.ndarray:
    """Distance [m] of points (..., 3) outside a solid to it (0 inside): the Box / Ball field ramp (prism: its bounding
    box), the cylinder's exact distance (_outside_distance_text)."""
    if solid.kind == 'sphere':
        return np.maximum(np.linalg.norm(points - np.array(solid.values[:3]), axis=-1) - solid.values[3], 0.0)
    if solid.kind == 'cylinder':
        local = solid.local(points)
        c_first, c_second, start, radius, length = solid.values
        radial = np.maximum(np.hypot(local[..., 0] - c_first, local[..., 1] - c_second) - radius, 0.0)
        return np.hypot(radial, np.maximum(np.maximum(start - local[..., 2], local[..., 2] - (start + length)), 0.0))
    low, high = solid.bounds()
    return np.linalg.norm(np.maximum(np.maximum(low - points, points - high), 0.0), axis=-1)


@dataclass(frozen=True)
class SizedRegion:
    """Element size `size` [m] inside a composite of gmsh3d Solids: kind 'solid' (solid) or 'union' /
    'intersection' / 'difference' (children; difference: the base first), ramping outside like a sized solid."""
    kind: str
    size: float
    solid: Solid | None = None
    children: tuple = ()

    def __post_init__(self):
        if self.kind not in REGION_KINDS:
            raise ValueError(f"SizedRegion kind must be one of {', '.join(REGION_KINDS)}, got {self.kind!r}")
        if (self.kind == 'solid') != (self.solid is not None) or (self.kind != 'solid') != bool(self.children):
            raise ValueError("SizedRegion: kind 'solid' takes a solid and no children, a composite children only")

    def bounds(self) -> tuple:
        """(low (3,), high (3,)) [m] box holding the region (union: the joined boxes, intersection: their overlap,
        difference: the base's)."""
        if self.kind == 'solid':
            return self.solid.bounds()
        boxes = [child.bounds() for child in self.children]
        if self.kind == 'difference':
            return boxes[0]
        lows, highs = np.array([box[0] for box in boxes]), np.array([box[1] for box in boxes])
        if self.kind == 'union':
            return lows.min(axis=0), highs.max(axis=0)
        return lows.max(axis=0), highs.min(axis=0)

    def sizes(self, points, growth, h_max, transition=None) -> np.ndarray:
        """Element size [m] at points (..., 3): the numpy twin of the gmsh field tree (geo_text), capped at h_max;
        transition (default 2 h_max) sets the ramp when growth is None."""
        transition = 2.0 * float(h_max) if transition is None else float(transition)
        slope = (h_max - self.size) / transition if growth is None else float(growth) - 1.0
        values = _region_values(self, np.asarray(points, dtype=np.float64), False, None, slope, float(h_max))
        return np.minimum(values, h_max)

    def surface_distance(self, points) -> np.ndarray:
        """Distance [m] of points (..., 3) to the region's surface: the max of the outside distance and
        the depth trees (children's sizes unused; inf deep in a part whose every face is clipped)."""
        points = np.asarray(points, dtype=np.float64)
        return np.maximum(_region_distance(self, points, False, None), _region_distance(self, points, True, None))

    def surface_sizes(self, points, growth, h_max, transition=None) -> np.ndarray:
        """Element size [m] at points (..., 3) of this region as a sized surface: size + slope x surface_distance,
        capped at h_max (the numpy twin of geo_text's sized_surfaces); transition as in sizes."""
        transition = 2.0 * float(h_max) if transition is None else float(transition)
        slope = (h_max - self.size) / transition if growth is None else float(growth) - 1.0
        return np.minimum(self.size + slope * self.surface_distance(points), h_max)


def _region_distance(region, points, inverted, clip) -> np.ndarray:
    """Distance [m] of points (..., 3) from where a region's size holds: outside it (0 inside), inverted the depth
    inside it (0 outside); composites as _region_values (min / max by De Morgan, clipped subtracted faces)."""
    if region.kind == 'solid':
        if inverted:
            return np.maximum(region.solid.depth(points, clip), 0.0)
        return _outside_distance(region.solid, points)
    values = [_region_distance(child, points, inverted != (region.kind == 'difference' and index > 0), child_clip)
              for index, child, child_clip in _child_clips(region, clip)]
    use_min = (region.kind == 'union') != inverted
    return reduce(np.minimum if use_min else np.maximum, values)


def _region_values(region, points, inverted, clip, slope, h_max) -> np.ndarray:
    """Field values of a region (inverted: size outside it, ramping up inside; the De Morgan twin of
    _region_fields); a difference hands its subtracted children the base's box as clip."""
    if region.kind == 'solid':
        solid = region.solid
        if inverted:
            return region.size + slope * np.maximum(solid.depth(points, clip), 0.0)
        return region.size + slope * _outside_distance(solid, points)
    values = []
    for index, child, child_clip in _child_clips(region, clip):
        values.append(_region_values(child, points, inverted != (region.kind == 'difference' and index > 0),
                                     child_clip, slope, h_max))
    use_min = (region.kind == 'union') != inverted
    return reduce(np.minimum if use_min else np.maximum, values)


def _child_clips(region, clip) -> list:
    """(index, child, clip) of a composite region: a difference's subtracted children get the base's bounds, other
    children keep the inherited clip."""
    if region.kind != 'difference':
        return [(index, child, clip) for index, child in enumerate(region.children)]
    base_box = region.children[0].bounds()
    return [(index, child, clip if index == 0 else base_box) for index, child in enumerate(region.children)]


@dataclass(frozen=True)
class SizedFace:
    """Axis-aligned rectangle of a tetrahedron size field: the plane normal to axis 0 / 1 / 2 at
    coordinate, extents low / high [m] along the two other axes (ascending axis order); element size `size` within
    `distance` of the rectangle, size + (growth - 1) x the distance beyond the band (gmsh: Max of two MathEvals)."""
    axis: int
    coordinate: float
    low: tuple
    high: tuple
    size: float
    distance: float = 0.0

    def face_distance(self, points) -> np.ndarray:
        """Distance [m] of points (..., 3) to the rectangle."""
        points = np.asarray(points, dtype=np.float64)
        squared = (points[..., self.axis] - self.coordinate) ** 2
        for axis, low, high in zip((k for k in range(3) if k != self.axis), self.low, self.high):
            outside = np.maximum(np.maximum(low - points[..., axis], points[..., axis] - high), 0.0)
            squared = squared + outside ** 2
        return np.sqrt(squared)

    def sizes(self, points, growth, h_max=np.inf) -> np.ndarray:
        """Element size [m] of this source at points (..., 3): the numpy twin of its MathEval field, capped at h_max."""
        beyond = np.maximum(self.face_distance(points) - self.distance, 0.0)
        return np.minimum(self.size + (float(growth) - 1.0) * beyond, h_max)


@dataclass(frozen=True)
class CadImport:
    """A STEP / IGES / BREP file merged into a gmsh tetrahedral mesh (OpenCASCADE ShapeFromFile): absolute path, scale
    [m per file unit] and translation (3,) [m]: model point = scale x file point + translation (file units as gmsh's
    reader returns them: STEP / IGES in millimetres unless the file or a gmsh option says otherwise, BREP as stored).
    Every volume of the file (cad_volume_bounds order) becomes fragments of its own (TetrahedronMesh.cad_volumes)."""
    path: str
    scale: float = 1e-3
    translation: tuple = (0.0, 0.0, 0.0)

    def __post_init__(self):
        if os.path.splitext(self.path)[1].lower() not in CAD_EXTENSIONS:
            raise ValueError(f"CadImport: {self.path!r} is no {' / '.join(CAD_EXTENSIONS)} file")
        if not (np.isfinite(self.scale) and self.scale > 0.0) or len(self.translation) != 3:
            raise ValueError(f'CadImport {self.path!r}: scale must be finite and > 0 and translation 3 values, got '
                             f'{self.scale!r}, {self.translation!r}')

    def model_bounds(self, executable=None, timeout=GMSH_TIMEOUT) -> np.ndarray:
        """(n, 6) float64 bounding boxes (x0, y0, z0, x1, y1, z1) [m] of the file's volumes in model coordinates
        (cad_volume_bounds scaled and moved)."""
        file_bounds = cad_volume_bounds(self.path, executable, timeout)
        shift = np.tile(np.asarray(self.translation, dtype=np.float64), 2)
        return file_bounds * float(self.scale) + shift


def mesh_solids_with_gmsh(window, solids, h_max, pml_widths=None, h_min=None, transition=None, executable=None,
                          timeout=GMSH_TIMEOUT, growth=None, curvature_factor=None, region_of=None, region_names=None,
                          periodic_axes=(), sized_faces=(), size_points=None, sized_regions=(), disk_cache=None,
                          timings=None, sized_surfaces=(), sheets=(), cad_imports=(), periodic_shift=0.0):
    """TetrahedronMesh of the window (x0, y0, z0, x1, y1, z1) [m] plus a PML shell of pml_widths {face: width [m]}
    with the solids conforming inside; h_max / h_min [m] (h_min default h_max / 100); size ramp outside a sized solid
    over (h_max - size) / (growth - 1) with a growth, else transition (default 2 h_max); region_of(points (m, 3)) ->
    int32 tags into region_names (default: the solids); periodic_axes ('x' / 'y' / 'z', no PML shell on them): hi-side
    surfaces meshed as images of the lo side (y_hi at x of y_lo at x - periodic_shift [m], wrapped); sized_faces
    (SizedFace), size_points ((n, 4) [x, y, z, h] [m], each growing like a sized solid) and sized_regions (SizedRegion:
    composites) refine near planes / points / inside composites, sized_surfaces (SizedRegion) near a region's surface
    only; disk_cache = cache folder ('' off, None: mesh_cache_folder's default); timings (a dict) gets the seconds of
    'gmsh' ('source' gmsh / disk / memory), 'region_tags',
    'mesh_tables'; sheets (fem.sheets3d.Sheet) are embedded zero-thickness planes (TetrahedronMesh.sheets: their faces,
    checked against the polygon area), cad_imports (CadImport) STEP / IGES / BREP volumes fragmented like the solids
    (TetrahedronMesh.cad_volumes: per element and imported volume, majority per gmsh fragment; region_of decides the
    region tags as before). RuntimeError when gmsh is missing or fails (a sheet the faces do not cover included),
    ValueError for a shell on a periodic axis."""
    executable = executable or find_gmsh()
    if executable is None:
        raise RuntimeError(f'mesher gmsh: executable not found (set {GMSH_ENVIRONMENT} or put gmsh on PATH)')
    window = tuple(float(value) for value in window)
    widths = {face: float((pml_widths or {}).get(face, 0.0)) for face in OUTER_FACES_3D}
    shelled = [axis for axis in periodic_axes if widths[f'{axis}_lo'] or widths[f'{axis}_hi']]
    if shelled:
        raise ValueError(f"mesher gmsh: periodic axes {', '.join(shelled)} carry a PML shell; a periodic axis has none")
    bounds = (window[0] - widths['x_lo'], window[1] - widths['y_lo'], window[2] - widths['z_lo'],
              window[3] + widths['x_hi'], window[4] + widths['y_hi'], window[5] + widths['z_hi'])
    h_min = float(h_max) / 100.0 if h_min is None else float(h_min)
    transition = 2.0 * float(h_max) if transition is None else float(transition)
    curvature_elements = (CURVATURE_ELEMENTS if curvature_factor is None
                          else max(int(np.ceil(2.0 * np.pi / float(curvature_factor))), 1))
    n_cad = sum(len(cad_volume_bounds(cad.path, executable, timeout)) for cad in cad_imports)
    geo = geo_text(bounds, window, solids, float(h_max), h_min, transition, growth, curvature_elements, periodic_axes,
                   sized_faces, size_points, sized_regions, sized_surfaces, sheets, cad_imports,
                   periodic_shift=periodic_shift)
    started = time.perf_counter()
    points, tets, entities, cad_volumes = _cached_gmsh_mesh(executable, geo, bounds, window, timeout, disk_cache,
                                                            timings, n_cad, sheets)
    meshed = time.perf_counter()
    if region_of is None:
        region_names = tuple(solid.name for solid in solids)

        def region_of(centroids):
            return region_tags(centroids, solids)
    built = build_tetrahedron_mesh(points, tets, window=window, entities=entities)
    tabled = time.perf_counter()
    if region_names:
        region = np.asarray(built.by_entity_majority(region_of(built.inset_centroids())), dtype=np.int32)
        built = replace(built, region=region, region_names=tuple(region_names))
    tagged = time.perf_counter()
    found = None
    if sheets:
        try:
            found = sheet_faces(built, sheets)
        except ValueError as exc:
            raise RuntimeError(f'mesher gmsh -3: {exc}') from None
    built = replace(built, sheets=found, cad_volumes=cad_volumes)
    if timings is not None:
        timings.update(gmsh=meshed - started, region_tags=tagged - tabled, mesh_tables=tabled - meshed)
    return built


def cad_volume_bounds(path, executable=None, timeout=GMSH_TIMEOUT) -> np.ndarray:
    """(n, 6) float64 bounding boxes (x0, y0, z0, x1, y1, z1) of the volumes of a STEP / IGES / BREP file in its own
    units, in gmsh's ShapeFromFile order (OpenCASCADE boxes: up to its tolerance looser than the shape); kept per (gmsh
    path, file path, size, mtime). RuntimeError when gmsh is missing or fails, the file holds no volume or shapes other
    than volumes; OSError when the file cannot be read."""
    executable = executable or find_gmsh()
    if executable is None:
        raise RuntimeError(f'mesher gmsh: executable not found (set {GMSH_ENVIRONMENT} or put gmsh on PATH)')
    path = os.path.abspath(path)
    status = os.stat(path)
    key = (os.path.abspath(executable), path, status.st_size, status.st_mtime_ns)
    with _GMSH_CACHE_LOCK:
        cached = _CAD_BOUNDS.get(key)
    if cached is not None:
        return cached.copy()
    geo = '\n'.join(['// open_sol CAD volume bounds (fem/gmsh3d.py)', 'SetFactory("OpenCASCADE");',
                     'Geometry.OCCScaling = 1;', f'cad() = ShapeFromFile("{_geo_path(path)}");',
                     'volumes() = Volume{:};',
                     'Printf("volumes %g %g", #cad(), #volumes()) > "bounds.txt";',
                     'If (#cad() == #volumes())', '  For i In {0 : #cad() - 1}',
                     '    box() = BoundingBox Volume{cad(i)};',
                     '    Printf("volume %.17g %.17g %.17g %.17g %.17g %.17g", box(0), box(1), box(2), box(3), box(4), '
                     'box(5)) >> "bounds.txt";', '  EndFor', 'EndIf']) + '\n'
    with tempfile.TemporaryDirectory(prefix='open_sol_gmsh_cad_') as folder:
        with open(os.path.join(folder, 'bounds.geo'), 'w', encoding='ascii') as handle:
            handle.write(geo)
        completed = subprocess.run([executable, 'bounds.geo', '-0', '-v', '2'], cwd=folder, capture_output=True,
                                   text=True, timeout=timeout)
        output = os.path.join(folder, 'bounds.txt')
        lines = []
        if os.path.isfile(output):
            with open(output, encoding='ascii', errors='replace') as handle:
                lines = [line.split() for line in handle.read().splitlines() if line.strip()]
    said = f'{completed.stdout}\n{completed.stderr}'.splitlines()
    failed = (completed.returncode != 0 or not lines or lines[0][0] != 'volumes'
              or any(line.lstrip().startswith('Error') for line in said))
    if failed:
        raise RuntimeError(f'gmsh could not import {path}: exit code {completed.returncode}; gmsh says: '
                           f'{gmsh_errors(completed)}')
    n_shapes, n_volumes = (int(float(value)) for value in lines[0][1:3])
    if n_volumes == 0 or n_shapes != n_volumes:
        raise RuntimeError(f'{path}: gmsh imports {n_shapes} shapes of which {n_volumes} are volumes; a CAD import '
                           'needs solids only (export the parts as solids, not surfaces or wires)')
    bounds = np.array([[float(value) for value in line[1:7]] for line in lines[1:] if line[0] == 'volume'],
                      dtype=np.float64).reshape(-1, 6)
    if len(bounds) != n_volumes or not np.isfinite(bounds).all():
        raise RuntimeError(f'{path}: gmsh reported {len(bounds)} volume bounds for {n_volumes} volumes')
    bounds.setflags(write=False)
    with _GMSH_CACHE_LOCK:
        _CAD_BOUNDS[key] = bounds
    return bounds.copy()


def _geo_path(path) -> str:
    """Absolute path as a .geo string body (forward slashes); ValueError for a quote or a non-ASCII character (the .geo
    is written in ASCII)."""
    text = os.path.abspath(path).replace('\\', '/')
    if '"' in text or not text.isascii():
        raise ValueError(f'gmsh .geo paths must be ASCII without double quotes, got {text!r}')
    return text


def _split_cad_copies(unit_nodes, tets, entities, n_cad) -> tuple:
    """([tets of the far copy of CAD volume k] per k, tets, entities of the rest) of raw gmsh arrays (normalised
    coordinates): the copies are the volume entities whose mean centroid x lies beyond CAD_COPY_SHIFT / 2, copy k
    around (k + 1) CAD_COPY_SHIFT (_cad_rows); RuntimeError when a copy is missing or extra, or reaches
    CAD_COPY_SHIFT / 2 beyond its place (a CAD shape spanning that many box sides)."""
    if not n_cad:
        return [], tets, entities
    _, entity_index, sizes = np.unique(entities, return_inverse=True, return_counts=True)
    entity_index = entity_index.reshape(-1)
    mean_x = np.bincount(entity_index, weights=unit_nodes[tets, 0].mean(axis=1), minlength=len(sizes)) / sizes
    copy_of_entity = np.where(mean_x > 0.5 * CAD_COPY_SHIFT, np.rint(mean_x / CAD_COPY_SHIFT).astype(np.int64) - 1,
                              -1)
    found = np.unique(copy_of_entity[copy_of_entity >= 0])
    if not np.array_equal(found, np.arange(n_cad)):
        raise RuntimeError(f'mesher gmsh -3: expected the far copies of {n_cad} CAD volumes, found copies '
                           f'{found.tolist()} (a CAD shape spans more than {0.5 * CAD_COPY_SHIFT:g} box sides, or '
                           'gmsh imported another volume count than its bounds query)')
    copy_of_tet = copy_of_entity[entity_index]
    copies = []
    for copy in range(n_cad):
        copy_tets = tets[copy_of_tet == copy]
        offsets = unit_nodes[np.unique(copy_tets)] - np.array([(copy + 1) * CAD_COPY_SHIFT, 0.0, 0.0])
        if np.abs(offsets).max() >= 0.5 * CAD_COPY_SHIFT:
            raise RuntimeError(f'mesher gmsh -3: CAD volume {copy} reaches {np.abs(offsets).max():.4g} box sides from '
                               f'the box; CAD shapes must stay within {0.5 * CAD_COPY_SHIFT:g} box sides of it')
        copies.append(copy_tets)
    main = copy_of_tet < 0
    return copies, tets[main], entities[main]


def _cad_membership(unit_nodes, tets, entities, copies) -> np.ndarray:
    """Bool (n_tets, n_copies): tetrahedron inside CAD volume k, decided per gmsh fragment (fragments conform to every
    CAD surface, so each lies wholly inside or outside a volume) by the share > 1/2 of its CAD_SAMPLES largest
    tetrahedra whose centroids, moved by the copy's shift, lie in the copy's own mesh (PointLocator3D; the faceting of
    the two meshes differs only at curved walls)."""
    from .sampling3d import PointLocator3D
    _, entity_index, sizes = np.unique(entities, return_inverse=True, return_counts=True)
    entity_index = entity_index.reshape(-1)
    corners = unit_nodes[tets]
    volumes = np.abs(span_adjugate(corners[:, 1:] - corners[:, :1])[0])
    order = np.lexsort((-volumes, entity_index))                    # by fragment, the largest first
    rank = np.arange(len(order)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    samples = order[rank < CAD_SAMPLES]
    sample_entities = entity_index[samples]
    centroids = corners[samples].mean(axis=1)
    counts = np.bincount(sample_entities, minlength=len(sizes))
    member = np.zeros((len(sizes), len(copies)), dtype=bool)
    for copy, copy_tets in enumerate(copies):
        used, local_tets = np.unique(copy_tets, return_inverse=True)
        copy_points = unit_nodes[used] - np.array([(copy + 1) * CAD_COPY_SHIFT, 0.0, 0.0])
        low, high = copy_points.min(axis=0), copy_points.max(axis=0)
        candidates = np.flatnonzero(((centroids >= low) & (centroids <= high)).all(axis=1))
        if candidates.size == 0:
            continue
        copy_mesh = build_tetrahedron_mesh(copy_points, local_tets.reshape(-1, 4))
        elements, _ = PointLocator3D(copy_mesh).locate(centroids[candidates])
        inside = np.bincount(sample_entities[candidates[elements >= 0]], minlength=len(sizes))
        member[:, copy] = inside > 0.5 * counts
    return member[entity_index]


def mesh_cache_folder(disk_cache=None):
    """Absolute folder of the on-disk gmsh cache, None when off: disk_cache when given ('' = off); else off inside
    default_disk_cache_off (the self-tests); else OPEN_SOL_MESH_CACHE (read per call; '' = off), unset =
    default_mesh_cache_folder."""
    if disk_cache is not None:
        folder = os.fspath(disk_cache)
    elif _DEFAULT_CACHE_OFF[0]:
        folder = ''
    else:
        folder = os.environ.get(MESH_CACHE_ENVIRONMENT)
        if folder is None:
            folder = default_mesh_cache_folder()
    return os.path.abspath(folder) if folder else None


def default_mesh_cache_folder() -> str:
    """The gmsh mesh cache folder local_data/mesh_cache next to the package."""
    from ..core.local_data import local_data_folder
    return local_data_folder('mesh_cache')


@contextlib.contextmanager
def default_disk_cache_off():
    """Inside (any thread): mesh_cache_folder(None) is off whatever OPEN_SOL_MESH_CACHE says (an explicit disk_cache
    still applies). api.selftest / selftest_examples enter it before the dependency trace: a disk hit would hide the
    mesher code from the selftest cache tracer."""
    with _GMSH_CACHE_LOCK:
        _DEFAULT_CACHE_OFF[0] += 1
    try:
        yield
    finally:
        with _GMSH_CACHE_LOCK:
            _DEFAULT_CACHE_OFF[0] -= 1


class MeshNotCached(RuntimeError):
    """Inside cached_meshes_only: the mesh would need a mesher run."""


@contextlib.contextmanager
def cached_meshes_only():
    """Inside (this thread): `gmsh -3` never runs; a mesh whose raw result is neither in memory nor in the disk cache
    raises MeshNotCached."""
    token = _cached_only.set(True)
    try:
        yield
    finally:
        _cached_only.reset(token)


def gmsh_run_count() -> int:
    """Number of `gmsh -3` runs in this process (self-tests: a mesh read from a cache runs none)."""
    return _GMSH_RUNS[0]


def _cached_gmsh_mesh(executable, geo, bounds, window, timeout, disk_cache=None, timings=None, n_cad=0,
                      sheets=()) -> tuple:
    """Copies of (points [m], tets, entities, cad_volumes (None without CAD volumes)) of `gmsh -3` on the .geo text,
    clipped to the box and snapped to its and the sheets' planes (n_cad far CAD copies split off and classified:
    _kept_mesh); the last GMSH_CACHE_SIZE results kept per (executable, .geo text, box) in memory, the raw gmsh arrays
    on disk when a cache folder is set (mesh_cache_folder); timings['source'] says which."""
    # the .geo is normalised: a uniformly scaled box gives the same text, so the clipped metres also key on the box
    key = (os.path.abspath(executable), geo, tuple(bounds), tuple(window))
    with _GMSH_CACHE_LOCK:
        cached = _GMSH_CACHE.get(key)
        if cached is not None:
            _GMSH_CACHE.move_to_end(key)
    source = 'memory'
    if cached is None:
        folder = mesh_cache_folder(disk_cache)
        path = None if folder is None else _disk_cache_path(folder, executable, geo)
        raw = None if path is None else _read_disk_mesh(path)
        completed, source = None, 'disk'
        if raw is None and _cached_only.get():
            raise MeshNotCached('no kept gmsh result for this mesh')
        if raw is None:
            *raw, completed = _run_gmsh(executable, geo, timeout)
            source = 'gmsh'
            if path is not None:
                _write_disk_mesh(path, *raw)
        cached = _clipped_mesh(*raw, bounds, window, completed, n_cad, sheets)
        with _GMSH_CACHE_LOCK:
            _GMSH_CACHE[key] = cached
            while len(_GMSH_CACHE) > GMSH_CACHE_SIZE:
                _GMSH_CACHE.popitem(last=False)
    if timings is not None:
        timings['source'] = source
    return tuple(None if array is None else array.copy() for array in cached)


def _disk_cache_path(folder, executable, geo):
    """Cache file of a (gmsh binary, .geo text) pair: sha256 of the format version, the binary's path, size and mtime
    and the text; None when the binary cannot be stat'ed."""
    try:
        status = os.stat(executable)
    except OSError:
        return None
    head = f'{_MESH_CACHE_FORMAT}\n{os.path.abspath(executable)}\n{status.st_size}\n{status.st_mtime_ns}\n'
    digest = hashlib.sha256((head + geo).encode('utf-8')).hexdigest()
    return os.path.join(folder, f'{_MESH_CACHE_PREFIX}{digest}.npz')


def _read_disk_mesh(path):
    """(unit nodes (n, 3), tets (m, 4), entities (m,)) of a cache file, None when missing, unreadable or inconsistent
    (the caller re-meshes and rewrites it); a hit refreshes the file's mtime (least recently used pruning)."""
    if not os.path.isfile(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            nodes, tets, entities = (np.array(data[name]) for name in ('nodes', 'tets', 'entities'))
    except Exception:   # noqa: BLE001 - truncated / corrupt zip, missing keys, permissions: re-mesh
        return None
    if not (nodes.ndim == 2 and nodes.shape[1] == 3 and tets.ndim == 2 and tets.shape[1] == 4 and len(tets)
            and entities.shape == (len(tets),) and np.issubdtype(tets.dtype, np.integer)
            and tets.min() >= 0 and tets.max() < len(nodes) and np.isfinite(nodes).all()):
        return None
    try:
        os.utime(path)
    except OSError:
        pass
    return nodes.astype(np.float64), tets.astype(np.int64), entities.astype(np.int64)


def _write_disk_mesh(path, nodes, tets, entities):
    """Save the raw gmsh arrays (a temporary file, then os.replace: readers never see a partial file) and prune the
    folder by mtime to MESH_CACHE_MAX_BYTES; failures are ignored (the cache is optional)."""
    folder = os.path.dirname(path)
    temporary = None
    try:
        os.makedirs(folder, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=folder, prefix=f'.{_MESH_CACHE_PREFIX}', suffix='.tmp')
        with os.fdopen(handle, 'wb') as stream:
            np.savez(stream, nodes=nodes, tets=tets, entities=entities)
        os.replace(temporary, path)
        temporary = None
    except (OSError, ValueError):
        return
    finally:
        if temporary is not None:
            try:
                os.remove(temporary)
            except OSError:
                pass
    _prune_disk_cache(folder, path)


def _prune_disk_cache(folder, kept_path):
    """Remove the least recently used cache files (oldest mtime first, never kept_path) while the folder's cache files
    exceed MESH_CACHE_MAX_BYTES."""
    try:
        files = [(entry.stat().st_mtime, entry.stat().st_size, entry.path) for entry in os.scandir(folder)
                 if entry.is_file() and entry.name.startswith(_MESH_CACHE_PREFIX) and entry.name.endswith('.npz')]
    except OSError:
        return
    total = sum(size for _, size, _ in files)
    for _, size, file_path in sorted(files):
        if total <= MESH_CACHE_MAX_BYTES:
            break
        if os.path.normcase(os.path.abspath(file_path)) == os.path.normcase(os.path.abspath(kept_path)):
            continue
        try:
            os.remove(file_path)
            total -= size
        except OSError:
            pass


def _run_gmsh(executable, geo, timeout) -> tuple:
    """(unit nodes, tets, entities, completed process) of `gmsh -3` on the .geo text as read from the .msh (normalised
    coordinates, every fragment); RuntimeError when gmsh fails."""
    _GMSH_RUNS[0] += 1
    with tempfile.TemporaryDirectory(prefix='open_sol_gmsh3d_') as folder:
        with open(os.path.join(folder, 'model.geo'), 'w', encoding='ascii') as handle:
            handle.write(geo)
        completed = subprocess.run([executable, 'model.geo', '-3', '-format', 'msh41', '-o', 'model.msh', '-v', '2'],
                                   cwd=folder, capture_output=True, text=True, timeout=timeout)
        msh_path = os.path.join(folder, 'model.msh')
        problem = None
        if completed.returncode != 0 or not os.path.isfile(msh_path):
            problem = f'exit code {completed.returncode}'
        elif any(line.lstrip().startswith('Error') for line in f'{completed.stdout}\n{completed.stderr}'.splitlines()):
            problem = 'errors (a .geo row gmsh could not read drops every later row, size fields included)'
        else:
            try:
                unit_nodes, tets, entities = read_msh_tetrahedra(msh_path)
            except (ValueError, RuntimeError) as exc:   # gmsh may report a .geo error and still exit 0
                problem = f'unreadable mesh ({exc})'
        if problem is not None:
            said = gmsh_errors(completed)
            raise RuntimeError(f'mesher gmsh -3: {problem}; gmsh says: {said}'
                               + (f'. {PERIODIC_CAUSE}' if 'periodic correspondence' in said else ''))
    return unit_nodes, tets, entities, completed


def _clipped_mesh(unit_nodes, tets, entities, bounds, window, completed=None, n_cad=0, sheets=()) -> tuple:
    """(points [m], tets, entities, cad_volumes) of raw gmsh arrays: the fragments inside the box kept (_kept_mesh),
    nodes within the snap slack of a box or window plane, or of a sheet's plane inside its polygon's box, moved onto
    it; completed = the gmsh process (None: read from the disk cache)."""
    origin, scale = _frame(bounds)
    try:
        points, tets, entities, cad_volumes = _kept_mesh(unit_nodes, tets, entities, bounds, origin, scale, n_cad)
    except RuntimeError as exc:   # say what gmsh wrote: its coordinates, volumes and messages
        said = 'nothing (read from the disk cache)' if completed is None else gmsh_errors(completed)
        raise RuntimeError(f'{exc}; {_layout_text(unit_nodes, tets, entities)}; gmsh says: {said}') from None
    slack = PLANE_TOLERANCE * scale * 1e3
    for axis in range(3):
        for value in (bounds[axis], bounds[3 + axis], window[axis], window[3 + axis]):
            points[np.abs(points[:, axis] - value) <= slack, axis] = value
    for sheet in sheets:
        first, second = SHEET_PLANE_AXES[sheet.axis]
        low, high = sheet.vertices.min(axis=0) - slack, sheet.vertices.max(axis=0) + slack
        near = ((np.abs(points[:, sheet.axis] - sheet.coordinate) <= slack) & (points[:, first] >= low[0])
                & (points[:, first] <= high[0]) & (points[:, second] >= low[1]) & (points[:, second] <= high[1]))
        points[near, sheet.axis] = sheet.coordinate
    return points, tets, entities, cad_volumes


_GMSH_CACHE = OrderedDict()
_GMSH_CACHE_LOCK = threading.Lock()   # the build worker and the GUI mesh preview may mesh at the same time
_GMSH_RUNS = [0]                      # gmsh_run_count
_cached_only = contextvars.ContextVar('gmsh_cached_only', default=False)   # cached_meshes_only
_DEFAULT_CACHE_OFF = [0]              # open default_disk_cache_off contexts (self-tests)
_CAD_BOUNDS = {}                      # cad_volume_bounds per (gmsh, file path, size, mtime)


def _kept_mesh(unit_nodes, tets, entities, bounds, origin, scale, n_cad=0) -> tuple:
    """(points [m], tets, entities, cad_volumes) of the fragments inside the box, unused nodes dropped, after the
    far copies of n_cad CAD volumes are split off (_split_cad_copies) and the kept tetrahedra classified against them
    (_cad_membership; cad_volumes None without CAD volumes); RuntimeError when the kept mesh reaches beyond the box or
    does not fill its volume."""
    copies, tets, entities = _split_cad_copies(unit_nodes, tets, entities, n_cad)
    keep = _inside_fragments(unit_nodes * scale + origin, tets, entities, bounds, scale)
    tets, entities = tets[keep], entities[keep]
    cad_volumes = _cad_membership(unit_nodes, tets, entities, copies) if n_cad else None
    used, tets = np.unique(tets, return_inverse=True)
    tets = tets.reshape(-1, 4)
    points = unit_nodes[used] * scale + origin
    beyond = np.maximum(np.array(bounds[:3]) - points.min(axis=0), points.max(axis=0) - np.array(bounds[3:]))
    if (beyond > _EXTENT_SLACK * scale).any():
        raise RuntimeError(f'mesher gmsh -3: the mesh reaches {beyond.max():.3g} m beyond the box {bounds} '
                           '(a kept volume crosses the box faces: the solids were not fragmented with it)')
    volume = np.abs(span_adjugate(points[tets[:, 1:]] - points[tets[:, :1]])[0]).sum() / 6.0
    box_volume = float(np.prod(np.array(bounds[3:]) - np.array(bounds[:3])))
    if abs(volume - box_volume) > _VOLUME_RTOL * box_volume:
        raise RuntimeError(f'mesher gmsh -3: the kept tetrahedra fill {volume / box_volume:.8g} of the box volume '
                           '(fragments overlap or are missing)')
    return points, tets, entities, cad_volumes


def _layout_text(unit_nodes, tets, entities) -> str:
    """What gmsh wrote, for failure messages: node extent in normalised units (the box is [0, 1] along its longest
    side) and per volume entity its tetrahedra and centroid extent."""
    def extent(points):
        low, high = points.min(axis=0), points.max(axis=0)
        return ' x '.join(f'[{a:.4g}, {b:.4g}]' for a, b in zip(low, high))

    centroids = unit_nodes[tets].mean(axis=1)
    parts = []
    for entity in np.unique(entities)[:12]:
        members = entities == entity
        parts.append(f'volume {int(entity)}: {int(members.sum())} tets, centroids {extent(centroids[members])}')
    return f'gmsh nodes (normalised) {extent(unit_nodes)}; ' + '; '.join(parts)


def _inside_fragments(points, tets, entities, bounds, scale) -> np.ndarray:
    """Bool per tetrahedron of the volume entities whose tetrahedron centroids lie mostly inside bounds; the solids'
    fragments outside the box are dropped."""
    slack = _EXTENT_SLACK * scale
    centroids = points[tets].mean(axis=1)
    inside = ((centroids >= np.array(bounds[:3]) - slack) & (centroids <= np.array(bounds[3:]) + slack)).all(axis=1)
    kept = [entity for entity in np.unique(entities) if inside[entities == entity].mean() > 0.5]
    if not kept:
        raise RuntimeError(f'mesher gmsh -3: no meshed volume lies inside the box {bounds}')
    return np.isin(entities, kept)


def _frame(bounds) -> tuple:
    """(origin (3,), scale) of the normalised coordinates (box corner 0, longest side 1)."""
    origin = np.array(bounds[:3], dtype=np.float64)
    return origin, float(max(bounds[3] - bounds[0], bounds[4] - bounds[1], bounds[5] - bounds[2]))


def _numbers(*values) -> str:
    """', '-joined plain decimals (gmsh_io.geo_number: never a numpy repr)."""
    return ', '.join(geo_number(value) for value in values)


def _box_command(tag, low, high):
    return f'Box({tag}) = {{{_numbers(*low, *(high[k] - low[k] for k in range(3)))}}};'


def geo_text(bounds, window, solids, h_max, h_min, transition, growth=None,
             curvature_elements=CURVATURE_ELEMENTS, periodic_axes=(), sized_faces=(), size_points=None,
             sized_regions=(), sized_surfaces=(), sheets=(), cad_imports=(), cuts=None, surface_sizes=(),
             near_points=(), periodic_shift=0.0) -> str:
    """OpenCASCADE .geo (module header) in coordinates normalised to the longest side of bounds; sized faces as a Max
    of two MathEval fields, size points ((n, 4) [x, y, z, h] [m]) as Ball fields of radius 0, sized regions as Min /
    Max trees (_region_fields), sized surfaces as Max(ramped tree, inverted tree); sheets (fem.sheets3d.Sheet) as plane
    surfaces and cad_imports (CadImport) as ShapeFromFile volumes plus their far copies, all fragmented with the box.
    fem.film_skin: cuts (not None): the solids' parts in the box alone, with the plane surfaces that these rows add to
    cuts[]; surface_sizes [(surface tag, size)]; near_points: as size_points, one distance field per size (sizes rounded
    down to steps of 15 %), quick for thousands. periodic_shift [m]: lines on the y sides cut them where the shifted
    pair folds (_periodic_rows)."""
    origin, scale = _frame(bounds)

    def unit(point):
        return (np.asarray(point, dtype=np.float64) - origin) / scale

    outer_low, outer_high = unit(bounds[:3]), unit(bounds[3:])
    rows = ['// open_sol tetrahedral mesh (fem/gmsh3d.py), coordinates normalised to the longest box side',
            'SetFactory("OpenCASCADE");', 'Mesh.MeshSizeExtendFromBoundary = 0;', 'Mesh.MeshSizeFromPoints = 0;',
            f'Mesh.MeshSizeFromCurvature = {int(curvature_elements)};', f'Mesh.MeshSizeMax = {_numbers(h_max / scale)};',
            f'Mesh.MeshSizeMin = {_numbers(h_min / scale)};', 'Mesh.Algorithm = 6;', 'Mesh.Algorithm3D = 1;',
            # Netgen off: gmsh 0.87 -> 0.47 s on a 10k-tet mesh, 9 % fewer tets, 1 % quality quantile 0.20 -> 0.17
            'Mesh.Optimize = 1;', 'Mesh.OptimizeNetgen = 0;', 'Mesh.ElementOrder = 1;', 'Mesh.SaveAll = 1;',
            *PINNED_OUTPUT_OPTIONS,
            _box_command(1, outer_low, outer_high)]
    has_shell = tuple(window) != tuple(bounds)
    rows.append('tools[] = {};')
    if has_shell:
        rows += [_box_command(2, unit(window[:3]), unit(window[3:])), 'tools[] += {2};']
    fields = []
    for index, solid in enumerate(solids):
        tag = _FIRST_SOLID_TAG + index
        if solid.kind == 'box':
            rows.append(_box_command(tag, unit(solid.values[:3]), unit(solid.values[3:])))
        elif solid.kind == 'sphere':
            centre = unit(solid.values[:3])
            rows.append(f'Sphere({tag}) = {{{_numbers(*centre, solid.values[3] / scale)}}};')
        elif solid.kind == 'cylinder':
            c_first, c_second, start, radius, length = solid.values
            base = unit(model_point(solid.axis, c_first, c_second, start))
            direction = np.array(model_point(solid.axis, 0.0, 0.0, length / scale))
            rows.append(f'Cylinder({tag}) = {{{_numbers(*base, *direction, radius / scale)}}};')
        else:
            rows += _prism_rows(tag, solid, unit)
        rows.append(f'tools[] += {{{tag}}};')
        if 0.0 < solid.size < h_max and solid.kind == 'cylinder':   # gmsh's Cylinder field has no ramp: MathEval
            slope = (h_max - solid.size) / transition if growth is None else float(growth) - 1.0
            ramp_text = (f'{_short_number(solid.size / scale)} + {_short_number(slope)} * '
                         f'{_outside_distance_text(solid, unit, scale)}')
            fields.append(_math_eval_rows(len(fields) + 1, ramp_text))
        elif 0.0 < solid.size < h_max:
            ramp = transition if growth is None else (h_max - solid.size) / (float(growth) - 1.0)
            fields.append(_size_field(len(fields) + 1, solid, unit, scale, h_max, ramp))
        if 0.0 < solid.edge_size < h_max:
            slope = (h_max - solid.edge_size) / transition if growth is None else float(growth) - 1.0
            for distance in _edge_distance_texts(solid, unit, scale):
                fields.append(_math_eval_rows(len(fields) + 1, f'{geo_number(solid.edge_size / scale)} + '
                                                               f'{geo_number(slope)} * {distance}'))
    if sheets:
        rows.append('sheets[] = {};')
    for index, sheet in enumerate(sheets):
        rows += _sheet_rows(index, sheet, unit)
    if cad_imports:
        rows += ['Geometry.OCCScaling = 1;', 'cad_copies = 0;']
    for index, cad in enumerate(cad_imports):
        rows += _cad_rows(index, cad, origin, scale)
    helpers = set()   # read by a Max field, never in the Min list; no MathEval reads another field (F<n>: gmsh hangs)
    for face in sized_faces:   # SizedFace.sizes is the numpy twin (meshing's estimate)
        if 0.0 < face.size < h_max:
            slope = (h_max - face.size) / transition if growth is None else float(growth) - 1.0
            size_number = len(fields) + 1
            for text in face_size_texts(face, origin, scale, slope):
                fields.append(_math_eval_rows(len(fields) + 1, text))
            fields.append([f'Field[{size_number + 2}] = Max;',
                           f'Field[{size_number + 2}].FieldsList = {{{size_number}, {size_number + 1}}};'])
            helpers.update((size_number, size_number + 1))
    active_points = np.asarray(size_points if size_points is not None else (), dtype=np.float64).reshape(-1, 4)
    active_points = active_points[(active_points[:, 3] > 0.0) & (active_points[:, 3] < h_max)]
    if len(active_points) > SIZE_VIEW_MIN_POINTS:   # module header "Size points": one view, not N Balls
        rows += _size_view_rows(active_points, bounds, unit, scale, h_max, growth, transition)
        number = len(fields) + 1
        fields.append([f'Field[{number}] = PostView;', f'Field[{number}].ViewIndex = 0;'])
        active_points = active_points[:0]
    for x, y, z, size in active_points:
        # h + (growth - 1) x distance up to h_max: Ball of radius 0 ramping over Thickness
        ramp = transition if growth is None else (h_max - size) / (float(growth) - 1.0)
        centre = unit((x, y, z))
        number = len(fields) + 1
        fields.append([f'Field[{number}] = Ball;', f'Field[{number}].Radius = 0;',
                       f'Field[{number}].Thickness = {_numbers(ramp / scale)};',
                       *(f'Field[{number}].{axis}Center = {_numbers(centre[k])};' for k, axis in enumerate('XYZ')),
                       f'Field[{number}].VIn = {_numbers(size / scale)};',
                       f'Field[{number}].VOut = {_numbers(h_max / scale)};'])
    for sized_region in sized_regions:   # the root goes into the Min list, its inner fields are helpers
        if 0.0 < sized_region.size < h_max:
            slope = (h_max - sized_region.size) / transition if growth is None else float(growth) - 1.0
            ramp = transition if growth is None else (h_max - sized_region.size) / (float(growth) - 1.0)
            _region_fields(sized_region, False, None, fields, helpers, unit, scale, h_max, slope, ramp)
    for sized_surface in sized_surfaces:   # size + slope |distance to the surface|: SizedRegion.surface_sizes
        if 0.0 < sized_surface.size < h_max:
            slope = (h_max - sized_surface.size) / transition if growth is None else float(growth) - 1.0
            outside = _region_fields(sized_surface, False, None, fields, helpers, unit, scale, h_max, slope, None,
                                     ramped=True)
            inside = _region_fields(sized_surface, True, None, fields, helpers, unit, scale, h_max, slope, None,
                                    ramped=True)
            _combined_field([outside, inside], 'Max', fields, helpers)
    for tag, size in surface_sizes:
        number = len(fields) + 1
        fields.append([f'Field[{number}] = Constant;', f'Field[{number}].VIn = {_numbers(size / scale)};',
                       f'Field[{number}].VOut = {_numbers(h_max / scale)};',
                       f'Field[{number}].SurfacesList = {{{int(tag)}}};', f'Field[{number}].IncludeBoundary = 0;'])
    near_points = np.asarray(near_points, dtype=np.float64).reshape(-1, 4)
    steps = np.floor(np.log(near_points[:, 3] / h_max) / np.log(1.15) + 1e-9)
    for step in np.unique(steps[steps < 0.0]):
        number, size = len(fields) + 1, h_max * 1.15 ** step
        ramp = transition if growth is None else (h_max - size) / (float(growth) - 1.0)
        places = [f'near[] += {{newp}}; Point(newp) = {{{_numbers(*unit(point))}}};'
                  for point in near_points[steps == step, :3]]
        fields.append(['near[] = {};', *places, f'Field[{number}] = Distance;',
                       f'Field[{number}].PointsList = {{near[]}};'])
        helpers.add(number)
        fields.append([f'Field[{number + 1}] = Threshold;', f'Field[{number + 1}].InField = {number};',
                       f'Field[{number + 1}].SizeMin = {_numbers(size / scale)};',
                       f'Field[{number + 1}].SizeMax = {_numbers(h_max / scale)};', f'Field[{number + 1}].DistMin = 0;',
                       f'Field[{number + 1}].DistMax = {_numbers(ramp / scale)};'])
    if cuts is not None:
        rows += [*cuts, 'parts() = BooleanIntersection{ Volume{tools[]}; Delete; }{ Volume{1}; Delete; };',
                 f"BooleanFragments{{ Volume{{parts()}}; Delete; }}{{ {'Surface{cuts[]}; Delete; ' if cuts else ''}}}"]
    elif has_shell or solids or cad_imports or sheets or periodic_shift:
        # every fragment is meshed and saved; the solids' parts outside the box are dropped after reading; a sheet
        # surface fragmented with the volumes becomes interior faces they conform to
        tools = ('Volume{tools[]}; ' if has_shell or solids or cad_imports else '') + ('Surface{sheets[]}; ' if sheets
                                                                                     else '')
        if periodic_shift:
            rows += _fold_rows(outer_low, outer_high, periodic_shift / scale)
            tools += 'Curve{folds[]}; '
        rows.append(f'BooleanFragments{{ Volume{{1}}; Delete; }}{{ {tools}Delete; }}')
    for field_rows in fields:
        rows += field_rows
    if fields:
        minimum = len(fields) + 1
        sizes = ', '.join(str(k) for k in range(1, minimum) if k not in helpers)
        rows += [f'Field[{minimum}] = Min;', f'Field[{minimum}].FieldsList = {{{sizes}}};',
                 f'Background Field = {minimum};']
    for axis in periodic_axes:
        rows += _periodic_rows('xyz'.index(axis), outer_low, outer_high, periodic_shift / scale)
    return '\n'.join(rows) + '\n'


def point_size_function(size_points, h_max, growth, transition):
    """Element size [m] at points (..., 3) of size points (n, 4) [x, y, z, h] as the Ball fields give it: min(h_max,
    min_i h_i + slope_i d_i), slope (growth - 1), else (h_max - h_i) / transition (one KD-tree per distinct size)."""
    from scipy.spatial import cKDTree
    size_points = np.asarray(size_points, dtype=np.float64).reshape(-1, 4)
    groups = []
    for size in np.unique(size_points[:, 3]):
        slope = (float(growth) - 1.0) if growth is not None else (h_max - size) / transition
        groups.append((float(size), slope, cKDTree(size_points[size_points[:, 3] == size, :3])))

    def sizes(points):
        points = np.asarray(points, dtype=np.float64)
        flat = points.reshape(-1, 3)
        result = np.full(len(flat), float(h_max))
        for size, slope, tree in groups:
            distance, _ = tree.query(flat)
            np.minimum(result, size + slope * distance, out=result)
        return result.reshape(points.shape[:-1])
    return sizes


def _size_view_rows(size_points, bounds, unit, scale, h_max, growth, transition) -> list:
    """.geo rows of the inline background view of many size points (module header "Size points"): SS tetrahedra of
    the Delaunay of the points and an h_max lattice over bounds, nodal values of point_size_function (normalised
    coordinates and sizes)."""
    from scipy.spatial import Delaunay
    low, high = np.asarray(bounds[:3], dtype=np.float64), np.asarray(bounds[3:], dtype=np.float64)
    axes = [np.linspace(low[k], high[k], max(int(np.ceil((high[k] - low[k]) / h_max)), 1) + 1) for k in range(3)]
    lattice = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    nodes = np.concatenate([lattice, np.clip(size_points[:, :3], low, high)])
    values = point_size_function(size_points, h_max, growth, transition)(nodes) / scale
    tets = Delaunay(nodes, qhull_options='QJ').simplices
    unit_nodes = unit(nodes)
    rows = ['View "open_sol_sizes" {']
    for tet in tets:
        coordinates = _numbers(*unit_nodes[tet].ravel())
        rows.append(f'SS({coordinates}){{{_numbers(*values[tet])}}};')
    rows.append('};')
    return rows


def _fold_rows(low, high, shift) -> list:
    """.geo rows of folds[]: the lines along z on y_lo at x_hi - shift and on y_hi at x_lo + shift."""
    rows = ['folds[] = {};']
    for name, x, y in (('lo', high[0] - shift, low[1]), ('hi', low[0] + shift, high[1])):
        rows += [_point_row(f'fold_{name}_0', (x, y, low[2])), _point_row(f'fold_{name}_1', (x, y, high[2])),
                 f'fold_{name} = newc; Line(fold_{name}) = {{fold_{name}_0, fold_{name}_1}};',
                 f'folds[] += {{fold_{name}}};']
    return rows


def _periodic_rows(axis, low, high, periodic_shift=0.0) -> list:
    """.geo rows making each surface on the hi side of the box (normalised low / high corners) along axis 0 / 1 / 2
    the image of the lo-side surface whose bounding box it matches after the translation by the box side (y with a
    periodic_shift: by that side and the shift along x, or the shift less the width beyond the fold)."""
    if axis == 1 and periodic_shift:
        width = float(high[0] - low[0])
        return [row for along in (periodic_shift, periodic_shift - width)
                for row in _translated_rows(axis, low, high, along)]
    return _translated_rows(axis, low, high)


def _translated_rows(axis, low, high, along_x=0.0) -> list:
    """_periodic_rows of one translation: the box side along axis and along_x along x."""
    name = 'xyz'[axis]
    shift = [float(along_x), 0.0, 0.0]
    shift[axis] = float(high[axis] - low[axis])
    slack = _EXTENT_SLACK
    side_high = [float(value) for value in high]
    side_high[axis] = float(low[axis])
    search = _numbers(*(value - slack for value in low), *(value + slack for value in side_high))
    lo, hi = f'periodic_lo_{name}', f'periodic_hi_{name}'
    image = ', '.join(f'lo_bounds({k}) {"-+"[sign]} {geo_number(slack)} + {geo_number(shift[k % 3])}'
                      for k, sign in zip(range(6), (0, 0, 0, 1, 1, 1)))
    matches = ' && '.join(f'Fabs(hi_bounds({k}) - {geo_number(shift[k % 3])} - lo_bounds({k})) < {geo_number(slack)}'
                          for k in range(6))
    return [f'// periodic {name}: hi-side surfaces are translated images of the lo side',
            f'{lo}() = Surface In BoundingBox{{{search}}};',
            f'For i In {{0 : #{lo}() - 1}}',
            f'  lo_bounds() = BoundingBox Surface{{{lo}(i)}};',
            f'  {hi}() = Surface In BoundingBox{{{image}}};',
            f'  For j In {{0 : #{hi}() - 1}}',
            f'    hi_bounds() = BoundingBox Surface{{{hi}(j)}};',
            f'    If ({matches})',
            f'      Periodic Surface{{{hi}(j)}} = {{{lo}(i)}} Translate{{{_numbers(*shift)}}};',
            '    EndIf',
            '  EndFor',
            'EndFor']


def _point_row(name, point) -> str:
    """.geo row creating Point `name` (a new tag) at a normalised point."""
    return f'{name} = newp; Point({name}) = {{{_numbers(*point)}}};'


def _prism_rows(tag, solid, unit) -> list:
    """.geo rows of a prism Solid as volume `tag`: per loop its points, lines and arcs (Circle when both radii agree, else
    Ellipse with the end on the longer radius as major-axis point: OpenCASCADE refuses a major radius below the minor
    one) and curve loop, then a Ruled ThruSections of the bottom and top loops (a linear taper exactly)."""
    rows, wires = [f'// prism {solid.name}'], []
    for level, (loop, along) in enumerate(zip(solid.loops, solid.values)):
        prefix = f'{tag}_{level}'
        count = len(loop)
        for index, (vertex, centre) in enumerate(loop):
            rows.append(_point_row(f'p{prefix}_{index}', unit(model_point(solid.axis, *vertex, along))))
            if centre is not None:
                rows.append(_point_row(f'q{prefix}_{index}', unit(model_point(solid.axis, *centre, along))))
        curves = []
        for index, (vertex, centre) in enumerate(loop):
            start, end, curve = f'p{prefix}_{index}', f'p{prefix}_{(index + 1) % count}', f'c{prefix}_{index}'
            if centre is None:
                rows.append(f'{curve} = newc; Line({curve}) = {{{start}, {end}}};')
            else:
                radii = _arc_radii(loop, index)
                first, second = (float(np.hypot(*radius)) for radius in radii)
                if abs(first - second) <= _CIRCLE_RTOL * max(first, second) or _arc_angle(*radii) != 0.5 * np.pi:
                    rows.append(f'{curve} = newc; Circle({curve}) = {{{start}, q{prefix}_{index}, {end}}};')
                else:
                    major = start if first > second else end
                    rows.append(f'{curve} = newc; Ellipse({curve}) = {{{start}, q{prefix}_{index}, {major}, {end}}};')
            curves.append(curve)
        rows.append(f"w{prefix} = newcl; Curve Loop(w{prefix}) = {{{', '.join(curves)}}};")
        wires.append(f'w{prefix}')
    rows.append(f"Ruled ThruSections({tag}) = {{{', '.join(wires)}}};")
    return rows


def _sheet_rows(index, sheet, unit) -> list:
    """.geo rows of a fem.sheets3d.Sheet: its polygon as points, lines, a curve loop and a Plane Surface added to
    sheets[] (fragmented with the volumes: their faces conform to it)."""
    points = sheet.points_3d()
    names = [f's{index}_p{k}' for k in range(len(points))]
    curves = [f's{index}_c{k}' for k in range(len(points))]
    rows = [f'// sheet {sheet.label} ({sheet.kind})', *(_point_row(name, unit(point)) for name, point in
                                                        zip(names, points))]
    rows += [f'{curve} = newc; Line({curve}) = {{{names[k]}, {names[(k + 1) % len(names)]}}};'
             for k, curve in enumerate(curves)]
    return rows + [f"s{index}_w = newcl; Curve Loop(s{index}_w) = {{{', '.join(curves)}}};",
                   f's{index}_s = news; Plane Surface(s{index}_s) = {{s{index}_w}};', f'sheets[] += {{s{index}_s}};']


def _cad_rows(index, cad, origin, scale) -> list:
    """.geo rows of a CadImport: ShapeFromFile, Dilate by scale / box side about the origin and Translate into the
    normalised frame, joined to the fragment tools, and a Duplicata of each volume moved CAD_COPY_SHIFT x (its number
    + 1) box sides along +x (never fragmented: the classifier meshes of _cad_membership). The comment row keys the mesh
    caches on the file's size and mtime."""
    status = os.stat(cad.path)
    factor = float(cad.scale) / scale
    shift = (np.asarray(cad.translation, dtype=np.float64) - origin) / scale
    name = f'cad_{index}'
    return [f'// cad import {index}: {_geo_path(cad.path)} ({status.st_size} bytes, mtime {status.st_mtime_ns} ns)',
            f'{name}() = ShapeFromFile("{_geo_path(cad.path)}");',
            f'Dilate {{{{0, 0, 0}}, {geo_number(factor)}}} {{ Volume{{{name}()}}; }}',
            f'Translate {{{_numbers(*shift)}}} {{ Volume{{{name}()}}; }}',
            f'tools[] += {name}();',
            f'For i In {{0 : #{name}() - 1}}',
            f'  Translate {{{geo_number(CAD_COPY_SHIFT)} * (cad_copies + 1), 0, 0}} '
            f'{{ Duplicata {{ Volume{{{name}(i)}}; }} }}',
            '  cad_copies += 1;',
            'EndFor']


def _offset_text(axis, value) -> str:
    """MathEval text of the normalised coordinate along axis minus value."""
    return f'({"xyz"[axis]} - ({geo_number(value)}))'


def _positive_squared(text) -> str:
    """MathEval text of max(text, 0)^2, written (u * u + u * Sqrt(u * u)) / 2."""
    return f'(({text}) * ({text}) + ({text}) * Sqrt(({text}) * ({text}))) / 2'


def _edge_distance_texts(solid, unit, scale) -> list:
    """MathEval expressions (normalised x, y, z; only arithmetic and Sqrt: gmsh >= 4.8) of the distance to each edge
    of a box (12) or cylinder rim (2, any axis); none for spheres and prisms; max(a, 0) written
    (a + Sqrt(a * a)) / 2."""
    def squared(text):
        return f'{text} * {text}'

    if solid.kind == 'cylinder':
        c_first, c_second, start, radius, length = solid.values
        first, second, along = FRAME_AXES[solid.axis]
        centre = unit(model_point(solid.axis, c_first, c_second, start))
        radial = (f'(Sqrt({squared(_offset_text(first, centre[first]))} + '
                  f'{squared(_offset_text(second, centre[second]))}) - {geo_number(radius / scale)})')
        return [f'Sqrt({squared(radial)} + {squared(_offset_text(along, rim))})'
                for rim in (centre[along], centre[along] + length / scale)]
    if solid.kind != 'box':
        return []
    low, high = unit(solid.values[:3]), unit(solid.values[3:])
    texts = []
    for along, first, second in _BOX_EDGE_AXES:
        below = f'({geo_number(low[along])} - {"xyz"[along]})'
        above = f'({"xyz"[along]} - {geo_number(high[along])})'
        outside = f'(({below} + Sqrt({squared(below)})) / 2 + ({above} + Sqrt({squared(above)})) / 2)'
        for first_value in (low[first], high[first]):
            for second_value in (low[second], high[second]):
                texts.append(f'Sqrt({squared(outside)} + {squared(_offset_text(first, first_value))} + '
                             f'{squared(_offset_text(second, second_value))})')
    return texts


def _region_fields(region, inverted, clip, fields, helpers, unit, scale, h_max, slope, ramp, ramped=False) -> int:
    """Number of the gmsh field of a SizedRegion (inverted: size outside, size + slope x depth inside), its inner
    fields appended to fields and named in helpers; De Morgan for inverted composites (SizedRegion.sizes is the twin);
    ramped: solids as size + slope x exact outside distance (MathEval) instead of Box / Ball / Cylinder fields;
    cylinder leaves always so (the Cylinder field's step left a refined ring's outer surface at h_max)."""
    if region.kind == 'solid':
        if not inverted and (ramped or region.solid.kind == 'cylinder'):
            outside = _outside_distance_text(region.solid, unit, scale)
            fields.append(_math_eval_rows(len(fields) + 1, f'{_short_number(region.size / scale)} + '
                                                           f'{_short_number(slope)} * {outside}'))
            return len(fields)
        if not inverted:
            fields.append(_size_field(len(fields) + 1, replace(region.solid, size=region.size), unit, scale, h_max,
                                      ramp))
            return len(fields)
        numbers = []
        texts = [text for text, kept in zip(_depth_texts(region.solid, unit, scale), _kept_faces(region.solid, clip))
                 if kept]
        for depth in texts:   # size + slope max(depth, 0): the Min over the faces is the ramp of the nearest one
            fields.append(_math_eval_rows(len(fields) + 1, f'{geo_number(region.size / scale)} + {geo_number(slope)} '
                                                           f'* ({depth} + Sqrt({depth} * {depth})) / 2'))
            numbers.append(len(fields))
        if not numbers:   # every face at / beyond the base's box: the base lies inside the solid
            fields.append(_math_eval_rows(len(fields) + 1, geo_number(h_max / scale)))
            numbers.append(len(fields))
        return _combined_field(numbers, 'Min', fields, helpers)
    numbers = [_region_fields(child, inverted != (region.kind == 'difference' and index > 0), child_clip, fields,
                              helpers, unit, scale, h_max, slope, ramp, ramped)
               for index, child, child_clip in _child_clips(region, clip)]
    return _combined_field(numbers, 'Min' if (region.kind == 'union') != inverted else 'Max', fields, helpers)


def _combined_field(numbers, kind, fields, helpers) -> int:
    """The one field of numbers, or a new Min / Max field over them (they become helpers)."""
    if len(numbers) == 1:
        return numbers[0]
    helpers.update(numbers)
    fields.append([f'Field[{len(fields) + 1}] = {kind};',
                   f"Field[{len(fields) + 1}].FieldsList = {{{', '.join(str(number) for number in numbers)}}};"])
    return len(fields)


def _short_number(value) -> str:
    """Plain decimal of a number at 12 significant digits, in parentheses (long MathEval texts stay below
    GEO_STRING_MAX; a negative value stays one operand)."""
    return f'({format(float(value), ".12g")})'


def _outside_distance_text(solid, unit, scale) -> str:
    """MathEval expression (normalised x, y, z; arithmetic and Sqrt only) of the exact distance outside a solid (a
    prism: its bounding box), 0 inside (the twin _outside_distance); max(u, 0)^2 written
    (u * u + u * Sqrt(u * u)) / 2."""
    def offset(axis, value):
        return f'({"xyz"[axis]} - {_short_number(value)})'

    if solid.kind == 'sphere':
        centre = unit(solid.values[:3])
        radial = ' + '.join(f'{offset(k, centre[k])} * {offset(k, centre[k])}' for k in range(3))
        beyond = f'(Sqrt({radial}) - {_short_number(solid.values[3] / scale)})'
        return f'({beyond} + Sqrt({beyond} * {beyond})) / 2'
    if solid.kind == 'cylinder':
        c_first, c_second, start, radius, length = solid.values
        first, second, along = FRAME_AXES[solid.axis]
        base = unit(model_point(solid.axis, c_first, c_second, start))
        radial = ' + '.join(f'{offset(k, base[k])} * {offset(k, base[k])}' for k in (first, second))
        name = 'xyz'[along]
        terms = [_positive_squared(f'Sqrt({radial}) - {_short_number(radius / scale)}'),
                 _positive_squared(f'{_short_number(base[along])} - {name}'),
                 _positive_squared(f'{name} - {_short_number(base[along] + length / scale)}')]
    else:   # a box; a prism by its bounding box
        low, high = (unit(corner) for corner in solid.bounds())
        terms = [term for k, name in enumerate('xyz')
                 for term in (_positive_squared(f'{_short_number(low[k])} - {name}'),
                              _positive_squared(f'{name} - {_short_number(high[k])}'))]
    return f"Sqrt({' + '.join(terms)})"


def _depth_texts(solid, unit, scale) -> list:
    """MathEval expressions (normalised x, y, z; arithmetic and Sqrt only) of the depth below each face of a solid in
    Solid.faces order, negative outside; Solid.depth is their minimum."""
    texts = []
    for face in solid.faces():
        if face is not None:
            axis, side, coordinate = face
            value = unit(tuple(coordinate if k == axis else 0.0 for k in range(3)))[axis]
            texts.append(_offset_text(axis, value) if side == 0 else f'(({geo_number(value)}) - {"xyz"[axis]})')
            continue
        if solid.kind == 'sphere':
            centre, axes = unit(solid.values[:3]), range(3)
        else:   # a cylinder's side about its axis
            centre = unit(model_point(solid.axis, solid.values[0], solid.values[1], 0.0))
            axes = FRAME_AXES[solid.axis][:2]
        radial = ' + '.join(f'{_offset_text(axis, centre[axis])} * {_offset_text(axis, centre[axis])}' for axis in axes)
        texts.append(f'({geo_number(solid.values[3] / scale)} - Sqrt({radial}))')
    return texts


def _math_eval_rows(number, text) -> list:
    """.geo rows of MathEval field `number`; ValueError when the expression exceeds GEO_STRING_MAX (gmsh stops reading
    the .geo at a longer string and meshes without every later row). Shorten with Max / Min fields combining several
    MathEvals, never a MathEval reading another field (F<n>: gmsh -3 then ran for minutes on a 15k-element cube)."""
    if len(text) > GEO_STRING_MAX:
        raise ValueError(f'mesher gmsh: MathEval field {number} has {len(text)} characters, gmsh reads at most '
                         f'{GEO_STRING_MAX} per .geo string')
    return [f'Field[{number}] = MathEval;', f'Field[{number}].F = "{text}";']


def face_size_texts(face, origin, scale, slope) -> tuple:
    """(size, ramp) MathEval expressions of a SizedFace (normalised x, y, z = (point - origin) / scale; arithmetic and
    Sqrt only); its size field is their Max: size + slope x max(distance to the rectangle - band, 0). max(u, 0)^2
    written (u * u + u * Sqrt(u * u)) / 2; below and above one side are never both positive, so their squares add."""
    def normalised(axis, value):
        return f'({geo_number((float(value) - float(origin[axis])) / scale)})'

    names = 'xyz'
    across = f'({names[face.axis]} - {normalised(face.axis, face.coordinate)})'
    terms = [f'{across} * {across}']
    for axis, low, high in zip((k for k in range(3) if k != face.axis), face.low, face.high):
        terms += [_positive_squared(normalised(axis, low) + ' - ' + names[axis]),
                  _positive_squared(names[axis] + ' - ' + normalised(axis, high))]
    distance = f"Sqrt({' + '.join(terms)})"
    size = geo_number(face.size / scale)
    return size, f'{size} + {geo_number(slope)} * ({distance} - ({geo_number(face.distance / scale)}))'


def _size_field(number, solid, unit, scale, h_max, transition) -> list:
    """Gmsh field rows giving a sphere / box / prism `solid` its size inside, h_max beyond the transition (cylinders:
    a MathEval ramp, never gmsh's Cylinder field, whose step has no transition)."""
    def setting(name, value):
        return f'Field[{number}].{name} = {_numbers(value)};'

    common = [setting('VIn', solid.size / scale), setting('VOut', h_max / scale)]
    if solid.kind == 'sphere':
        centre = unit(solid.values[:3])
        return [f'Field[{number}] = Ball;', setting('Radius', solid.values[3] / scale),
                setting('Thickness', transition / scale),
                *(setting(f'{axis}Center', centre[k]) for k, axis in enumerate('XYZ')), *common]
    if solid.kind in ('box', 'prism'):   # a prism is sized over its bounding box
        low, high = (unit(corner) for corner in solid.bounds())
        return [f'Field[{number}] = Box;', setting('Thickness', transition / scale),
                *(setting(f'{axis}Min', low[k]) for k, axis in enumerate('XYZ')),
                *(setting(f'{axis}Max', high[k]) for k, axis in enumerate('XYZ')), *common]
    raise ValueError(f'_size_field: no Ball / Box field for a {solid.kind!r} solid (cylinders take a MathEval ramp)')


def read_msh_tetrahedra(path) -> tuple:
    """(nodes (n, 3), tetrahedra (m, 4) node indices, volume entity tag per tetrahedron (m,)) of a .msh 4.1 ASCII
    file (other element types skipped; gmsh_io.read_msh_blocks)."""
    tags, coordinates, parametric, blocks = read_msh_blocks(path)
    if parametric:
        raise RuntimeError('mesher gmsh -3: parametric node coordinates are not read (Mesh.SaveParametric = 0)')
    tets = [(entity, nodes[:, :4]) for entity, kind, nodes in blocks if kind == _TETRAHEDRON_TYPE]
    if not tets:
        raise RuntimeError('mesher gmsh -3: the mesh has no tetrahedra')
    return (coordinates, node_index(tags)[np.concatenate([nodes for _, nodes in tets])],
            np.concatenate([np.full(len(nodes), entity, dtype=np.int64) for entity, nodes in tets]))
