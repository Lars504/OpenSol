"""Host field containers of the Session reads (FieldData, LineProfile, VolumeData) and the cut-plane axis names;
model.session re-exports them. Also the phasor-partner rule of the phase animations (phasor_partner, phase_animates:
the field pages of api.pages and the canvas animation, one rule)."""
from dataclasses import dataclass, replace

import numpy as np

from ..core.backend import to_host
from ..core.renderer import FieldInfo
from ..viz.display_reduce import DisplayReduction

COORDINATE_AXES = ('x', 'y', 'z')
PLANE_AXES = {'z': ('x', 'y'), 'y': ('x', 'z'), 'x': ('y', 'z')}   # in-plane (u, v) axes of a cut normal to axis


def layer_axis(cells):
    """'x' | 'y' across which a 3D window of `cells` (nx, ny, nz) is one cell thick, so that its z cut shows one row of
    cells only and the cut normal to that axis the field (snapshots store it too: study.stored_cut_planes); None: the z
    cut is a picture of its own."""
    if len(cells) != 3 or cells[2] < 2:
        return None
    return 'y' if cells[1] == 1 else 'x' if cells[0] == 1 else None


@dataclass(eq=False)
class ElementValues:
    """A field on a triangle mesh as one number per element: values float32 (m,), its mean over each element of the
    window that holds the field (elements of walls, holes and absorbing layers are left out), each side of a material
    outline with its own; centroids float64 (m, 2) [m] and areas float64 (m,) [m^2] of those elements (read-only, shared
    by the fields and snapshots of a mesh; curved elements: of the curved shape)."""
    values: np.ndarray
    centroids: np.ndarray
    areas: np.ndarray

    def integrate(self, weight=None) -> float:
        """Integral over the elements of field(x, y) w(x, y) dx dy; weight: None (1), a function w(x, y) of the
        centroid arrays [m], or an array (m,). Exact in the field alone; a weight is taken at the centroids, so the
        error falls with the square of the element size. Axisymmetric models: include the ring, w = 2 pi x."""
        return float(np.sum(np.asarray(self.values, dtype=np.float64) * self._weights(weight)))

    def mean(self, weight=None) -> float:
        """integrate(weight) / the integral of the weight."""
        return self.integrate(weight) / float(np.sum(self._weights(weight)))

    def _weights(self, weight):
        if weight is None:
            return self.areas
        weights = np.asarray(weight(*self.centroids.T) if callable(weight) else weight, dtype=np.float64)
        if weights.shape not in ((), self.areas.shape):
            raise ValueError(f'the weight has shape {weights.shape}: give a function w(x, y) of arrays, or one number '
                             f'per element {self.areas.shape}')
        return weights * self.areas


@dataclass
class FieldData:
    """Host copy of one field over the physical window; values[i, j] = (u, v) along `axes` ((x, y) unless a 3D side
    cut), extent (u0, u1, v0, v1) [m]; x_centers / y_centers are the u / v centres. A polar / spherical window comes
    as a containing-cell image over its drawing-plane box (NaN outside the sector, native_shape set), or with
    field(native=True) on its cells: axes ('r', 'phi' | 'theta'), v in rad, mapped_centres set."""
    physics: str
    component: str
    values: np.ndarray          # float32 2D, fresh copy
    extent: tuple
    info: FieldInfo
    time: float
    time_label: str | None
    x_centers: np.ndarray | None = None   # cell centres when values sit on native (possibly non-uniform) cells;
    y_centers: np.ndarray | None = None   # None = uniform cells over extent
    native_shape: tuple | None = None     # (nu, nv) window cells when values are a display resampling (reduction)
    plane: tuple | None = None            # 3D models: (normal axis 'x' | 'y' | 'z', cell-centre position [m]); None 2D
    axes: tuple = ('x', 'y')              # names of the values' first / second axis (PLANE_AXES of the plane)
    unfolded: bool = False                # already mirrored over the mirror faces (core.mirror.unfold_field)
    mapped_centres: tuple | None = None   # native polar / spherical cells: drawing-plane (x, y) centres [m], float64
                                          # (nu, nv) each; None otherwise
    mesh: str = ''                        # model mesh the field lives on (S7.2); '' outside a Session / older saves
    triangulation: tuple | None = None    # triangle meshes: (nodes (n, 2) float64 [m], triangles (k, 3) int32, node
                                          # values (n,) float32) of the display triangulation; values = its raster
    reduction: DisplayReduction | None = None   # values that stand for several native cells / nodes per pixel: how
                                                # (viz.display_reduce; 'nearest' = cell samples); None = native or
                                                # finer pixels
    display: 'FieldData | None' = None    # values that are cell samples (stored snapshots above SNAPSHOT_PIXELS,
                                          # polar / spherical images, triangle rasters): the display image of the
                                          # same state (default reduction) display paths show (display_data); None:
                                          # shown as they are
    active_triangles: np.ndarray | None = None   # bool (k,) per display triangle: True in the elements that hold the
                                          # field, False in walls and holes of its physics (node values there: 0, NaN or
                                          # older ones); None: not known (older saves, no solution, or a physics that
                                          # does not tell)
    elements: ElementValues | None = None   # triangle meshes: the field's mean per element, with centroids and areas
                                          # (weighted integrals); None: other meshes, older saves
    keeps_cells = False   # True: a stored polar / spherical field with its (r, angle) cells (mapped_fields)

    @property
    def stored_bytes(self) -> int:
        """Host bytes it holds of its own: values, triangle node and element values (every FieldData of a mesh view
        shares the nodes, triangles, centroids and areas) and the display image's values."""
        return (self.values.nbytes + (0 if self.triangulation is None else np.asarray(self.triangulation[2]).nbytes)
                + (0 if self.elements is None else self.elements.values.nbytes)
                + (0 if self.display is None else self.display.values.nbytes))

    # model.mapped_fields.MappedFieldData keeps its cells through these; dataclasses.replace paints its picture
    def without_display(self):
        return replace(self, display=None)

    def relabelled(self, time_label):
        return replace(self, time_label=time_label)

    def blank(self):
        """Copy whose values (and display image) are NaN."""
        elements = self.elements
        if elements is not None:
            elements = replace(elements, values=np.full_like(elements.values, np.nan))
        return replace(self, values=np.full_like(self.values, np.nan), elements=elements,
                       display=None if self.display is None else self.display.blank())

    def painted(self):
        """FieldData with arrays of its own where they would be shared pictures (mapped_fields); else itself."""
        return self

    def native_cells(self):
        """The field(native=True) form: the (r, angle) cells of a stored polar / spherical field that keeps them; else
        itself (a triangle mesh: its cells are `elements`, beside the picture in values)."""
        return self


@dataclass
class LineProfile:
    """Host field profile along a 3D segment or a line of a triangle mesh (Session.segment_profile, cut_line_profile):
    containing-cell (or trilinear) values, on triangles and tetrahedra the solution at the sample points; NaN outside
    the window; centres = (x, y(, z)) [m] of the sampled cells (trilinear, element meshes: the sample points)."""
    physics: str
    component: str
    distance: np.ndarray        # float64 [m] from start
    values: np.ndarray          # float64
    centres: tuple              # (x, y, z) float64 arrays [m], NaN outside the window; (x, y) on triangles
    start: tuple                # as many coordinates [m]
    end: tuple
    info: FieldInfo
    time: float
    time_label: str | None
    interface: str = ''         # triangles: the interface selection whose side it reads, '' = none
    projection: str = ''        # ... and the part of the vector (INTERFACE_PROJECTIONS)

    @property
    def stored_bytes(self) -> int:
        """Host bytes of its arrays."""
        return sum(array.nbytes for array in (self.distance, self.values, *self.centres))


@dataclass
class VolumeData:
    """Host copy of a 3D field on the window cells (Session.volume): values[i, j, k] at centres (x, y, z) [m]."""
    physics: str
    component: str
    values: np.ndarray          # float32 (wx, wy, wz)
    centres: tuple              # (x, y, z) float64 cell-centre arrays [m]
    info: FieldInfo
    time: float
    time_label: str | None


DISPLAY_REDUCTIONS = ('peak', 'mean')   # reductions whose values are no cell values (envelopes / area means)


def display_data(field_data):
    """The FieldData display paths show (canvas, Field tab, replay frames, browser pages, figures of what is shown):
    its display image when it carries one (FieldData.display), else the field itself: native cells (the display path
    reduces them), a Session.display_field image, or cell samples without one (a save before display images, a
    parity-sector combination: their reduction says 'nearest', so does the title)."""
    return field_data if field_data.display is None else field_data.display


CUTS_ARE_SAMPLED = ('a stored cut holds only the points it was sampled with, and they are never interpolated. Set the '
                    "study's cut_samples (GUI: Study, 'Picture points of cut planes') and run the model again")


def finer_picture(field_data) -> bool:
    """True when the display image holds more samples of the field than its values (StudySpec.cut_samples), so none of
    its pixels stands for several."""
    display = field_data.display
    return (display is not None and display.reduction is None and field_data.reduction is None
            and display.values.size > field_data.values.size)


def analysis_data(field_data, what):
    """field_data for an analysis read (`what`: a line profile, a curve error, an export of cell values): cells or
    cell samples, its display image dropped; ValueError when its values are a display reduction (DISPLAY_REDUCTIONS:
    per-pixel envelopes or means, not cell values)."""
    reduction = field_data.reduction
    if reduction is not None and reduction.mode in DISPLAY_REDUCTIONS:
        counts = ' x '.join(f'{count:g}' for count in reduction.per_pixel)
        raise ValueError(f"{what}: field '{field_data.physics}.{field_data.component}' holds a display image "
                         f'({reduction.mode} of up to {counts} {reduction.unit} per pixel), not cell values: read '
                         'Session.field or the stored snapshot values instead')
    return field_data.without_display()


def blank_field(field_data):
    """Copy of a FieldData whose values (and display image) are NaN (a physics a snapshot holds no solution of)."""
    return field_data.blank()


def one_value(values):
    """values, or where every item has the same bits their first item as an array of the same number of axes, which
    broadcasts to them."""
    values = np.asarray(values)
    if values.size < 2 or values.dtype.itemsize not in (4, 8):
        return values
    bits = values.view(np.uint32 if values.dtype.itemsize == 4 else np.uint64)
    first = bits.flat[0]
    if bits.flat[-1] != first or bits.flat[bits.size // 2] != first or not (bits == first).all():
        return values
    return values.flat[:1].reshape((1,) * values.ndim)


def host_float32(device_values):
    """Fresh C-contiguous float32 numpy copy of a device (or numpy) array."""
    return np.array(to_host(device_values), dtype=np.float32, order='C')


def phasor_partner(key, field_names):
    """(partner key, sign) of a phasor field 'physics.<base>_re' / '_im' whose partner ('_im' / '_re') is among
    field_names ('physics.component' keys): the field at phase wt is field cos(wt) + sign * partner sin(wt), i.e.
    Re / Im[(re + j im) exp(j wt)] (time convention exp(+j wt)): sign -1 for the '_re' field (re cos - im sin), +1 for
    the '_im' field (im cos + re sin). (None, 1.0) for any other field. Animate only when phase_animates(info)."""
    physics, _, component = key.partition('.')
    base, _, part = component.rpartition('_')
    if not base or part not in ('re', 'im'):
        return None, 1.0
    partner = f"{physics}.{base}_{'im' if part == 're' else 're'}"
    if partner not in field_names:
        return None, 1.0
    return partner, (-1.0 if part == 're' else 1.0)


def phase_animates(info):
    """True when a phasor field's phase animation means something (FieldInfo info): a signed quantity that is not a
    phase itself (parity 'phase_*': the argument of a phasor, a '_re' / '_im' name notwithstanding)."""
    return bool(info.signed) and not str(info.parity or '').startswith('phase_')
