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
- Body totals of these densities: core.body_totals.body_totals (volumes and centres: StressFaces.items, grid_items)."""
import numpy as np

from .backend import array_module_of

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
    return xp.sqrt(deviation / xp.maximum(magnitude, 1e-300))


def face_weight(xp, d_a, d_b):
    """Weight of side a's traction on a face: 1 where a is more vacuum-like, 0 where b is, 1/2 on a tie."""
    scale = FACE_TIE * xp.maximum(xp.maximum(d_a, d_b), 1e-12)
    return xp.where(d_a < d_b - scale, 1.0, xp.where(d_b < d_a - scale, 0.0, 0.5))


def _checked(flux, intensity, d, measure):
    if len(flux) < d or len(intensity) < d:
        raise ValueError(f'Maxwell stress: {d} components needed, got {len(flux)} flux and {len(intensity)} '
                         'intensity components')
    if measure is not None and measure.shape != flux[0].shape:
        raise ValueError(f'Maxwell stress: measure shape {measure.shape} != field shape {flux[0].shape}')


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


def mesh_force(geometry, flux, intensity, d, *, vacuum, measure=None):
    """(d,) per-element force densities [N/m^3] of the face scheme on a triangle / tetrahedron mesh (StressFaces);
    flux / intensity: (B, H) or (D, E) per-element components, vacuum: MU0 / EPS0, measure: optional per-element
    vacuum measure replacing vacuum_measure (module rules)."""
    _checked(flux, intensity, d, measure)
    xp = array_module_of(flux[0])
    a, b, S, volume, r = geometry.on(xp)
    interior = b >= 0
    b_safe = xp.where(interior, b, 0)
    if measure is None:
        measure = vacuum_measure(flux, intensity, vacuum)
    weight = xp.where(interior, face_weight(xp, measure[a], measure[b_safe]), 1.0)
    n = volume.shape[0]
    fg = sum(time_product(f, g) for f, g in zip(intensity, flux))
    force = []
    for i in range(d):
        def traction(items):
            flow = sum(time_product(intensity[i][items], flux[j][items]) * S[j] for j in range(d))
            return flow - 0.5 * fg[items] * S[i]
        t = weight * traction(a) + (1.0 - weight) * xp.where(interior, traction(b_safe), 0.0)
        total = xp.bincount(a, weights=t, minlength=n) - xp.bincount(b_safe, weights=xp.where(interior, t, 0.0),
                                                                     minlength=n)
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
