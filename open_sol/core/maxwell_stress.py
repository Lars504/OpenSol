"""Maxwell-stress force densities of a field pair (F, G) = (H, B) magnetic or (E, D) electric on a tensor grid, a
triangle or a tetrahedron mesh, real instantaneous or complex peak phasors (xp-generic: numpy / cupy arrays of the
field's own backend).

Rules:
- Stress tensor T_ij = F_i G_j - 1/2 delta_ij F . G per cell / element (complex peak phasors: the time average
  1/2 Re(F_i G_j* - 1/2 delta_ij F . G*)); the force of an item is the sum of T . S over its faces / its volume, with
  the face value taken from the more vacuum-like side (vacuum_measure |G - c F| / |G| smaller, c = the vacuum constant
  of the pair: MU0 for (H, B), EPS0 for (E, D); equal within FACE_TIE: the mean). So the force summed over a body
  surrounded by vacuum is exactly the vacuum Maxwell stress integrated over its outer faces (the discrete total),
  wherever the interface force lands inside it. Axisymmetric: ring-weighted faces and volumes (the ring angle dropped:
  densities do not depend on it) plus the hoop term f_r += 1/2 F . G / r (T_phiphi = -1/2 F . G).
- The measure is 0 where G = 0: a field-free item (inside an ideal conductor, E = D = 0) ties with vacuum and would
  halve the force on it; such callers pass their own `measure` (large inside the body).
- Outer faces: the item's own stress (a body reaching the window edge gets the stress there, as if vacuum continued).
- Body totals of these densities: core.body_totals.body_totals (volumes and centres: StressFaces.items, grid_items).
- Surface totals (SurfaceFaces, surface_totals): the force and torque of one body straight from the stress of the items
  just outside it, F = sum T . S and M = sum r x (T . S) over the body's outer faces (S outward, r the face centre):
  exact for a body surrounded by vacuum whatever lies inside (held electrodes with E = D = 0, magnets, anisotropic
  material, whose densities carry a body torque the item-centre moments of body_totals miss). A face on the window
  edge or beside an invalid item (PML, an infinite-element layer) takes the body item's own stress.
- Unmeshed thin gaps (set_gaps of StressFaces / SurfaceFaces: mesh faces carrying a gap of constant c between two
  touching parts, G . n single-valued, F_t free to jump): what lies beside a part there is the gap, not the element
  across it, so each part takes the stress of the gap at its own side (gap_side_fields: G_n the mean of the two
  elements, F_n = G_n / c, F_t the part's own, continuous across its surface)."""
import numpy as np

from .backend import array_module_of, to_host
from .body_totals import pad_totals_2d
from .constants import FACES_3D

FACE_TIE = 1e-3                  # relative difference of the vacuum measure below which a face takes the mean


def time_product(a, b):
    """a b (real) or the time average 1/2 Re(a b*) (complex peak phasors)."""
    xp = array_module_of(a)
    if xp.iscomplexobj(a) or xp.iscomplexobj(b):
        return 0.5 * (a * xp.conj(b)).real
    return a * b


def vacuum_measure(flux, intensity, vacuum):
    """|G - c F| / |G| per item (0 in vacuum, large in polarisable / permeable or magnetised material; 0 where G = 0);
    flux G = B / D components, intensity F = H / E components, vacuum c = MU0 / EPS0."""
    xp = array_module_of(flux[0])
    deviation = sum(xp.abs(g - vacuum * f) ** 2 for g, f in zip(flux, intensity))
    magnitude = sum(xp.abs(g) ** 2 for g in flux)
    return xp.sqrt(deviation / xp.maximum(magnitude, np.finfo(magnitude.dtype).tiny))


def face_weight(xp, d_a, d_b):
    """Weight of side a's traction on a face: 1 where a is more vacuum-like, 0 where b is, 1/2 on a tie."""
    scale = FACE_TIE * xp.maximum(xp.maximum(d_a, d_b), 1e-12)
    return xp.where(d_a < d_b - scale, 1.0, xp.where(d_b < d_a - scale, 0.0, 0.5))


def gap_side_fields(own_flux, other_flux, own_intensity, area, constant) -> tuple:
    """(flux, intensity) component lists inside an unmeshed thin gap of constant c (m,) (mu0 mu_r) at one part's
    side of its faces (module rules), from the per-face components of the part's element (own_*) and of the element
    across the gap; area: the d area-vector components (either orientation, > 0 long)."""
    xp = array_module_of(own_intensity[0])
    d = len(area)
    length = xp.sqrt(sum(area[k] ** 2 for k in range(d)))
    normal = [area[k] / length for k in range(d)]
    flux_normal = 0.5 * sum((own_flux[k] + other_flux[k]) * normal[k] for k in range(d))
    jump = flux_normal / constant - sum(own_intensity[k] * normal[k] for k in range(d))
    intensity = [own_intensity[k] + normal[k] * jump for k in range(d)]
    return [constant * component for component in intensity], intensity


def _gap_arrays(faces, constants, count) -> tuple:
    """(faces int64, constants float64) of set_gaps, checked: one positive finite constant per distinct mesh face."""
    faces = np.asarray(faces, dtype=np.int64)
    constants = np.asarray(constants, dtype=np.float64)
    if faces.ndim != 1 or constants.shape != faces.shape:
        raise ValueError(f'thin gaps: faces {faces.shape} and constants {constants.shape} must be equal 1D arrays')
    if faces.size and (faces.min() < 0 or faces.max() >= count or np.unique(faces).size != faces.size):
        raise ValueError('thin gaps: the faces must be distinct mesh faces')
    if not (np.isfinite(constants).all() and (constants > 0.0).all()):
        raise ValueError('thin gaps: the constants must be finite and > 0')
    return faces, constants


def _checked(flux, intensity, d, measure):
    if len(flux) < d or len(intensity) < d:
        raise ValueError(f'Maxwell stress: {d} components needed, got {len(flux)} flux and {len(intensity)} '
                         'intensity components')
    if measure is not None and measure.shape != flux[0].shape:
        raise ValueError(f'Maxwell stress: measure shape {measure.shape} != field shape {flux[0].shape}')


def _sum_by_index(xp, indices, values, n):
    """Float64 (n,) sums of real values per index (all in [0, n)): numpy one bincount; cupy cupyx.scatter_add on the
    device (cupy.bincount syncs on min / max of the indices per call)."""
    if xp is np:
        return np.bincount(indices, weights=values, minlength=n)
    import cupyx   # (GPU-only branch: xp is cupy)
    out = xp.zeros(n, dtype=np.float64)
    cupyx.scatter_add(out, indices, values.astype(np.float64, copy=False))
    return out


# ---- triangle / tetrahedron meshes ----
class StressFaces:
    """Faces of a triangle / tetrahedron mesh (host numpy, moved to the field backend on first use): owner a, neighbour
    b (-1 outer boundary), area vectors S (d, n_faces) pointing from a to b (axisymmetric: x r at the face midpoint,
    the ring angle dropped), item volumes (axisymmetric: area x r_centroid), r_centroid and the item centroids
    (d, n)."""

    def __init__(self, mesh, axisymmetric):
        points = mesh.points
        if points.shape[1] == 2:
            items = mesh.triangles
            pairs, owners = mesh.edges, mesh.edge_elements
            p, q = points[pairs[:, 0]], points[pairs[:, 1]]
            normal = np.stack([q[:, 1] - p[:, 1], p[:, 0] - q[:, 0]], axis=1)
            middle = 0.5 * (p + q)
            volume = mesh.areas()
        else:
            if axisymmetric:
                raise ValueError('Maxwell stress: an axisymmetric solve has a 2D (r, z) mesh, got a tetrahedron mesh')
            items = mesh.tets
            pairs, owners = mesh.faces, mesh.face_elements
            p0, p1, p2 = (points[pairs[:, k]] for k in range(3))
            normal = 0.5 * np.cross(p1 - p0, p2 - p0)
            middle = (p0 + p1 + p2) / 3.0
            volume = mesh.volumes()
        centroids = points[items].mean(axis=1)
        a = owners[:, 0].astype(np.int64)
        b = owners[:, 1].astype(np.int64)
        flip = np.einsum('fd,fd->f', normal, middle - centroids[a]) < 0.0
        normal[flip] *= -1.0
        self.r = None
        if axisymmetric:
            normal = normal * middle[:, :1]
            self.r = centroids[:, 0].copy()
            volume = volume * self.r
        self.a, self.b, self.S, self.volume = a, b, normal.T.copy(), np.asarray(volume, dtype=np.float64)
        self.centroids = np.ascontiguousarray(centroids.T, dtype=np.float64)
        self._device = {}
        self._gaps = None            # (mesh faces, constants) of unmeshed thin gaps (set_gaps)
        self._device_gaps = {}

    def set_gaps(self, faces, constants) -> None:
        """Unmeshed thin gaps on mesh faces (k,) of constants c (k,): mesh_force gives each side the gap's stress
        (module rules). ValueError for a face without an element on both sides."""
        faces, constants = _gap_arrays(faces, constants, self.a.size)
        if (self.b[faces] < 0).any():
            raise ValueError('thin gaps: a gap face lies on the mesh boundary')
        self._gaps = (faces, constants) if faces.size else None
        self._device_gaps = {}

    def gaps_on(self, xp):
        """(faces, constants, owners a, neighbours b, S (d, k)) of the thin gaps on xp (cached), None without any."""
        if self._gaps is None:
            return None
        if xp not in self._device_gaps:
            faces, constants = self._gaps
            self._device_gaps[xp] = tuple(xp.asarray(value) for value in (faces, constants, self.a[faces],
                                                                         self.b[faces], self.S[:, faces]))
        return self._device_gaps[xp]

    def on(self, xp):
        """(a, b, S, volume, r) on the array module xp (cached)."""
        if xp not in self._device:
            convert = (lambda value: None if value is None else xp.asarray(value))
            self._device[xp] = tuple(convert(value) for value in (self.a, self.b, self.S, self.volume, self.r,
                                                                  self.centroids))
        return self._device[xp][:5]

    def items(self, xp):
        """(volume (n,), centroids tuple of d (n,)) on xp for core.body_totals.body_totals."""
        self.on(xp)
        volume, centroids = self._device[xp][3], self._device[xp][5]
        return volume, tuple(centroids[k] for k in range(centroids.shape[0]))


def _gap_tractions(gaps, flux, intensity, d) -> tuple:
    """(T . S into the owners a, T . S out of the neighbours b): d per-face lists each, of StressFaces.gaps_on (S
    from a to b), each side with the gap's stress at its own surface."""
    _, constants, a, b, S = gaps

    def side(own, other):
        G, F = gap_side_fields([flux[k][own] for k in range(d)], [flux[k][other] for k in range(d)],
                               [intensity[k][own] for k in range(d)], S, constants)
        fg = sum(time_product(F[k], G[k]) for k in range(d))
        return [sum(time_product(F[i], G[j]) * S[j] for j in range(d)) - 0.5 * fg * S[i] for i in range(d)]
    return side(a, b), side(b, a)


def mesh_force(geometry, flux, intensity, d, *, vacuum, measure=None):
    """(d,) per-element force densities [N/m^3] of the face scheme on a triangle / tetrahedron mesh (StressFaces);
    flux / intensity: (B, H) or (D, E) per-element components, vacuum: MU0 / EPS0, measure: optional per-element
    vacuum measure replacing vacuum_measure (module rules); faces of geometry.set_gaps: the gap's stress per side."""
    _checked(flux, intensity, d, measure)
    xp = array_module_of(flux[0])
    a, b, S, volume, r = geometry.on(xp)
    gaps = geometry.gaps_on(xp)
    gap_tractions = None if gaps is None else _gap_tractions(gaps, flux, intensity, d)
    interior = b >= 0
    b_safe = xp.where(interior, b, 0)
    if measure is None:
        measure = vacuum_measure(flux, intensity, vacuum)
    weight = xp.where(interior, face_weight(xp, measure[a], measure[b_safe]), 1.0)
    n = volume.shape[0]
    fg = sum(time_product(f, g) for f, g in zip(intensity, flux))
    owners = xp.concatenate([a, b_safe])   # each face's traction into its owner, minus it into the neighbour
    force = []
    for i in range(d):
        def traction(items):
            flow = sum(time_product(intensity[i][items], flux[j][items]) * S[j] for j in range(d))
            return flow - 0.5 * fg[items] * S[i]
        t = weight * traction(a) + (1.0 - weight) * xp.where(interior, traction(b_safe), 0.0)
        t_out = xp.where(interior, t, 0.0)
        if gap_tractions is not None:
            t[gaps[0]], t_out[gaps[0]] = gap_tractions[0][i], gap_tractions[1][i]
        total = _sum_by_index(xp, owners, xp.concatenate([t, -t_out]), n)
        force.append(total / volume)
    if r is not None:
        force[0] = force[0] + 0.5 * fg / r
    return force


# ---- tensor grids ----
def _along(vector, axis, d):
    view = [1] * d
    view[axis] = -1
    return vector.reshape(view)


def _grid_cells(domain, d, axisymmetric, xp):
    """(widths per axis, cell volume (broadcast), r_faces, r_centres (broadcast)) on xp; r_* None when planar."""
    widths = [xp.asarray(width) for width in domain.cell_widths()[:d]]
    volume = 1.0
    for axis in range(d):
        volume = volume * _along(widths[axis], axis, d)
    r_faces = r_centres = None
    if axisymmetric:
        if d != 2:
            raise ValueError(f'axisymmetric Maxwell stress: an (r, z) grid has 2 axes, got {d}')
        edges = np.asarray(domain.cell_edges()[0], dtype=np.float64)
        if edges[0] < -1e-12 * max(abs(edges[-1]), 1.0):
            raise ValueError('axisymmetric Maxwell stress: the grid reaches r < 0')
        r_faces = xp.asarray(np.maximum(edges, 0.0))
        r_centres = _along(0.5 * (r_faces[1:] + r_faces[:-1]), 0, d)
        volume = volume * r_centres
    return widths, volume, r_faces, r_centres


def grid_items(domain, d, axisymmetric, xp):
    """(cell volume, cell centres tuple of d) on xp, each broadcastable to the full grid (axisymmetric: volume x r,
    the ring angle dropped, centre r as grid_force uses it) for core.body_totals.body_totals."""
    _, volume, _, r_centres = _grid_cells(domain, d, axisymmetric, xp)
    centres = [_along(xp.asarray(np.asarray(centre, dtype=np.float64)), axis, d)
               for axis, centre in enumerate(domain.cell_centers()[:d])]
    if axisymmetric:
        centres[0] = r_centres
    return volume, tuple(centres)


def grid_force(domain, flux, intensity, d, axisymmetric, *, vacuum, measure=None):
    """(d,) full-grid force densities [N/m^3] of the face scheme on a tensor grid (faces by slicing); flux /
    intensity: (B, H) or (D, E) full-grid components, vacuum: MU0 / EPS0, measure: optional full-grid vacuum measure
    replacing vacuum_measure (module rules)."""
    _checked(flux, intensity, d, measure)
    xp = array_module_of(flux[0])
    widths, volume, r_faces, r_centres = _grid_cells(domain, d, axisymmetric, xp)
    shape = flux[0].shape
    if measure is None:
        measure = vacuum_measure(flux, intensity, vacuum)
    fg = sum(time_product(f, g) for f, g in zip(intensity, flux))
    force = [xp.zeros(shape, dtype=np.float64) for _ in range(d)]
    for k in range(d):   # faces normal to axis k
        other = 1.0
        for axis in range(d):
            if axis != k:
                other = other * _along(widths[axis], axis, d)

        def face_area(part):
            """Area of the faces normal to k at the face positions `part` (a slice of the n + 1 faces)."""
            if not axisymmetric:
                return other
            return other * (_along(r_faces[part], 0, d) if k == 0 else r_centres)

        lo = tuple(slice(None, -1) if axis == k else slice(None) for axis in range(d))
        hi = tuple(slice(1, None) if axis == k else slice(None) for axis in range(d))
        first = tuple(slice(0, 1) if axis == k else slice(None) for axis in range(d))
        last = tuple(slice(-1, None) if axis == k else slice(None) for axis in range(d))
        area_inner, area_first, area_last = face_area(slice(1, -1)), face_area(slice(0, 1)), face_area(slice(-1, None))
        weight = face_weight(xp, measure[lo], measure[hi])
        for i in range(d):
            T = time_product(intensity[i], flux[k]) - (0.5 * fg if i == k else 0.0)
            flow = (weight * T[lo] + (1.0 - weight) * T[hi]) * area_inner
            force[i][lo] += flow
            force[i][hi] -= flow
            force[i][first] -= T[first] * area_first
            force[i][last] += T[last] * area_last
    force = [component / volume for component in force]
    if axisymmetric:
        force[0] = force[0] + 0.5 * fg / r_centres
    return force


# ---- surface totals of one body ----
class SurfaceFaces:
    """Outer surface of one body (host numpy, built once per body: mesh_surface / grid_surface): items (m,) int64 flat
    indices into the field arrays (size items each) of the item whose stress acts on each face, area (d, m) outward
    area vectors [m^2] (planar 2D per unit depth [m]; axisymmetric x r at the face, the ring angle dropped), points
    (d, m) face centres [m], touched: the outer faces (FACES_3D names) the body reaches, window (lo..., hi...) [m] of
    the physical window (core.body_totals.reached_planes); element meshes also faces (m,) the mesh face and owners (m,)
    the body element of each row (set_gaps), None on a tensor grid. read_items: every item the stress reads, `items`
    then the body elements beside the thin gaps."""

    def __init__(self, items, area, points, size, touched, window, faces=None, owners=None):
        self.items = np.ascontiguousarray(items, dtype=np.int64)
        self.area = np.ascontiguousarray(area, dtype=np.float64)
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        self.size = int(size)
        self.touched = frozenset(touched)
        self.window = tuple(float(value) for value in window)
        if self.area.shape != self.points.shape or self.area.shape[1:] != self.items.shape:
            raise ValueError(f'SurfaceFaces: items {self.items.shape}, area {self.area.shape} and points '
                             f'{self.points.shape} disagree')
        self.faces = None if faces is None else np.ascontiguousarray(faces, dtype=np.int64)
        self.owners = None if owners is None else np.ascontiguousarray(owners, dtype=np.int64)
        if (self.faces is None) != (self.owners is None) or (
                self.faces is not None and not self.faces.shape == self.owners.shape == self.items.shape):
            raise ValueError('SurfaceFaces: faces and owners go together, one per item')
        self.gap_rows = np.zeros(0, dtype=np.int64)   # rows lying on a thin gap, their constants c
        self.gap_constants = np.zeros(0)
        self.read_items = self.items
        self._device = {}

    def set_gaps(self, faces, constants) -> None:
        """Unmeshed thin gaps on mesh faces (k,) of constants c (k,): the surface rows on them take the gap's stress
        at the body's side (module rules); gap faces off this surface are ignored. ValueError on a tensor grid."""
        if self.faces is None:
            raise ValueError('thin gaps: the surface of a tensor grid has no mesh faces')
        faces, constants = _gap_arrays(faces, constants, np.iinfo(np.int64).max)
        _, self.gap_rows, found = np.intersect1d(self.faces, faces, assume_unique=True, return_indices=True)
        self.gap_constants = constants[found]
        self.read_items = np.concatenate([self.items, self.owners[self.gap_rows]])
        self._device = {}

    def items_on(self, xp):
        """read_items on the array module xp (cached)."""
        if xp not in self._device:
            self._device[xp] = xp.asarray(self.read_items)
        return self._device[xp]

    @property
    def nbytes(self) -> int:
        arrays = (self.items, self.area, self.points, self.faces, self.owners)
        return int(sum(array.nbytes for array in arrays if array is not None))


def mesh_surface(mesh, body, valid=None, axisymmetric=False) -> SurfaceFaces:
    """SurfaceFaces of the host bool (n_elements,) `body` on a triangle / tetrahedron mesh: every edge / face between a
    body element and a non-body one (or the mesh boundary), oriented out of the body, the stress item the neighbour
    when it exists and is `valid` (host bool per element, None = all), else the body element itself."""
    points = mesh.points
    dims = points.shape[1]
    body = np.asarray(body, dtype=bool)
    n_items = mesh.n_elements
    if body.shape != (n_items,):
        raise ValueError(f'mesh_surface: body mask shape {body.shape} != ({n_items},)')
    valid = np.ones(n_items, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if dims == 2:
        connectivity, pairs, owners = mesh.triangles, mesh.edges, mesh.edge_elements
        tags = {face: indices for face, indices in mesh.edge_tags.items() if face in FACES_3D[:4]}
    else:
        if axisymmetric:
            raise ValueError('mesh_surface: an axisymmetric solve has a 2D (r, z) mesh, got a tetrahedron mesh')
        connectivity, pairs, owners = mesh.tets, mesh.faces, mesh.face_elements
        tags = mesh.face_tags
    a = owners[:, 0].astype(np.int64)
    b = owners[:, 1].astype(np.int64)
    interior = b >= 0
    in_a = body[a]
    in_b = interior & body[np.where(interior, b, 0)]
    chosen = np.flatnonzero(in_a != in_b)
    a, b, in_a = a[chosen], b[chosen], in_a[chosen]
    inner = np.where(in_a, a, b)                 # the body element of each face
    outer = np.where(in_a, b, a)                 # its neighbour (-1: the mesh boundary)
    usable = outer >= 0
    usable[usable] = valid[outer[usable]]
    items = np.where(usable, outer, inner)
    corners = points[pairs[chosen]]              # (m, d, d) the face's nodes
    middle = corners.mean(axis=1)
    if dims == 2:
        p, q = corners[:, 0], corners[:, 1]
        normal = np.stack([q[:, 1] - p[:, 1], p[:, 0] - q[:, 0]], axis=1)
    else:
        normal = 0.5 * np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    centroid = points[connectivity[inner]].mean(axis=1)
    flip = np.einsum('fd,fd->f', normal, middle - centroid) < 0.0
    normal[flip] *= -1.0
    if axisymmetric:
        normal *= middle[:, :1]
    touched = set()
    for face, indices in tags.items():
        indices = np.asarray(indices, dtype=np.int64)
        boundary = owners[indices, 0] if indices.size else indices
        if boundary.size and bool(body[boundary[boundary >= 0]].any()):
            touched.add(face)
    return SurfaceFaces(items, normal.T, middle.T, n_items, touched, mesh.window, faces=chosen, owners=inner)


def grid_surface(domain, body, axisymmetric=False) -> SurfaceFaces:
    """SurfaceFaces of the host bool full-grid `body` on a Cartesian tensor grid, cropped to the physical window (PML
    cells are no body cells): the faces between a body cell and a free one take the free cell's stress, the window
    edge faces of body cells their own. ValueError on a polar / spherical / 1D grid."""
    coordinates = getattr(domain, 'coordinates', None)
    if coordinates is not None and (coordinates.grid != 'cartesian' or coordinates.line):
        raise ValueError(f"surface totals need a Cartesian 2D / 3D grid, got coordinates '{coordinates.grid}'"
                         f"{' (1D line)' if coordinates.line else ''}")
    body = np.asarray(body, dtype=bool)
    dims = body.ndim
    if axisymmetric and dims != 2:
        raise ValueError(f'axisymmetric surface totals: an (r, z) grid has 2 axes, got {dims}')
    window = domain.physical_window()[:dims]
    inner = body[window]
    starts = [part.start for part in window]
    edges = [np.asarray(domain.cell_edges()[axis][part.start:part.stop + 1], dtype=np.float64)
             for axis, part in enumerate(window)]
    centres = [0.5 * (axis_edges[1:] + axis_edges[:-1]) for axis_edges in edges]
    widths = [np.diff(axis_edges) for axis_edges in edges]
    if axisymmetric and edges[0][0] < -1e-12 * max(abs(edges[0][-1]), 1.0):
        raise ValueError('axisymmetric surface totals: the window reaches r < 0')
    groups = []   # (window cell indices of the stress cell, sign, face coordinate along the axis, axis)
    for axis in range(dims):
        count = inner.shape[axis]
        lo = tuple(slice(0, count - 1) if k == axis else slice(None) for k in range(dims))
        hi = tuple(slice(1, count) if k == axis else slice(None) for k in range(dims))
        for mask, shift, sign in ((inner[lo] & ~inner[hi], 1, 1.0), (inner[hi] & ~inner[lo], 0, -1.0)):
            cells = list(np.nonzero(mask))
            face = edges[axis][cells[axis] + 1]
            cells[axis] = cells[axis] + shift
            groups.append((cells, sign, face, axis))
        for index, sign, face_edge in ((0, -1.0, edges[axis][0]), (count - 1, 1.0, edges[axis][-1])):
            layer = np.take(inner, index, axis=axis)
            cells = list(np.nonzero(layer))
            cells.insert(axis, np.full(cells[0].shape, index, dtype=np.int64))
            groups.append((cells, sign, np.full(cells[0].shape, face_edge), axis))
    items, area, points = [], [], []
    for cells, sign, face, axis in groups:
        if not cells[0].size:
            continue
        magnitude = np.ones(cells[0].shape)
        for k in range(dims):
            if k != axis:
                magnitude = magnitude * widths[k][cells[k]]
        if axisymmetric:
            magnitude = magnitude * (np.maximum(face, 0.0) if axis == 0 else centres[0][cells[0]])
        vector = np.zeros((dims, cells[0].size))
        vector[axis] = sign * magnitude
        position = np.stack([face if k == axis else centres[k][cells[k]] for k in range(dims)])
        items.append(np.ravel_multi_index(tuple(c + start for c, start in zip(cells, starts)), body.shape))
        area.append(vector)
        points.append(position)
    if not items:
        raise ValueError('surface totals: the body selects no cell of the physical window')
    touched = {face for face in FACES_3D[:2 * dims]
               if bool(np.take(inner, 0 if face.endswith('lo') else -1, axis='xyz'.index(face[0])).any())}
    window_box = (*(axis_edges[0] for axis_edges in edges), *(axis_edges[-1] for axis_edges in edges))
    return SurfaceFaces(np.concatenate(items), np.concatenate(area, axis=1), np.concatenate(points, axis=1),
                        body.size, touched, window_box)


def surface_totals(surface, flux, intensity, axisymmetric=False, ring_angle=None) -> tuple:
    """(F, M) (3,) host float64 about the origin of the stress T = F G - 1/2 (F . G) I (time average of complex peak
    phasors) of flux / intensity (B, H or D, E: per-item arrays of surface.size items, any backend) over the surface
    faces (rows on a thin gap, surface.set_gaps: the gap's); 2D padded by core.body_totals.pad_totals_2d (planar per
    unit depth; axisymmetric the ring force F_z with ring_angle required). One device-to-host copy of the surface
    items' values."""
    d = surface.area.shape[0]
    if len(flux) < d or len(intensity) < d:
        raise ValueError(f'surface totals: {d} components needed, got {len(flux)} flux and {len(intensity)} intensity '
                         'components')
    components = (*flux[:d], *intensity[:d])
    for component in components:
        if component.size != surface.size:
            raise ValueError(f'surface totals: a field of {component.size} items, the surface was built for '
                             f'{surface.size}')
    xp = array_module_of(components[0])
    items = surface.items_on(xp)
    values = np.asarray(to_host(xp.stack([xp.take(component.reshape(-1), items) for component in components])))
    values = values.astype(np.complex128 if np.iscomplexobj(values) else np.float64, copy=False)
    count = surface.items.size
    G, F = values[:d, :count], values[d:, :count]
    S = surface.area
    rows = surface.gap_rows
    if rows.size:
        G[:, rows], F[:, rows] = gap_side_fields(values[:d, count:], G[:, rows], values[d:, count:], S[:, rows],
                                                 surface.gap_constants)
    fg = sum(time_product(F[k], G[k]) for k in range(d))
    traction = np.stack([sum(time_product(F[i], G[j]) * S[j] for j in range(d)) - 0.5 * fg * S[i]
                         for i in range(d)])
    force = traction.sum(axis=1)
    points = surface.points
    if d == 2:
        torque = float(np.sum(points[0] * traction[1] - points[1] * traction[0]))
        return pad_totals_2d(force, torque, axisymmetric, ring_angle)
    moment = np.cross(points.T, traction.T).sum(axis=0)
    return force.copy(), np.asarray(moment, dtype=np.float64)
