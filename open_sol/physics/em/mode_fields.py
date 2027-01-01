"""Complex fields of em_modes modes at points that carry their integration weights, on grids (cell centres) and
triangles (quadrature points): one read for overlap integrals, the nonlinear overlap and Results.mode_fields."""
# A reader (GridModePoints, TriangleModePoints) holds the points of one cross-section; read(mode) gives the fields of any
# mode solved on that mesh, so products of several modes, also of different wavelengths, are sums over the same points.
# Only points of the window: the absorbing layer holds stretched, unphysical fields (a guided mode has nothing there).
# Grid: E_x / E_y sit on the cell faces across which they are normal, where they jump with the permittivity; the mean of
# D = eps_face E over a cell's two faces, divided by the cell's permittivity, is second order there, the plain mean of E
# first order. H and E_z take plain means.
# Energy: a mode of 1 W carries W = 1/4 int (eps0 d(omega eps)/d omega |E|^2 + mu0 mu |H|^2) dA per length and v_g = P / W
# (lossless, no solve at a second frequency). A bend enters as in the solve: its mapped eps and mu.
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, EPS0, MU0
from .cross_section_modes import to_centres
from .fem_modes import _mode_samples, _sample_fields, layout_on_elements, sample_permeability

E_NAMES, H_NAMES = ('ex', 'ey', 'ez'), ('hx', 'hy', 'hz')
QUADRATURE_DEGREE = 6        # products of three fields of quadratic elements
NEGLIGIBLE_REAL_SHARE = 1e-3   # a real part below this share of the modulus is not what a reader expects
LAYER_SHARE = 1e-2           # of the energy in the absorbing layer, where the group index from the window goes wrong
ENERGY_RELATIVE_STEP = 1e-3  # omega step of d(omega eps)/d omega


@dataclass(frozen=True, eq=False)
class ModeFields:
    """Complex fields of one mode at n points with integration weights. The fields are peak phasors F(x, y) of
    F exp(j (omega t - beta z)), scaled to 1 W: 0.5 * np.sum(weights * np.real(ex * np.conj(hy) - ey * np.conj(hx))) is 1
    for a guided mode. Two ModeFields of one model have the same points, so np.sum(weights * a.ex * np.conj(b.hy)) is an
    overlap integral over the whole cross-section: weights count the mirror images (integrands that are odd about a
    mirror plane integrate to 0 and must be left out)."""
    mode: int                 # number in the mode table (1 = highest index)
    wavelength: float         # [m]
    beta: complex             # [1/m], Im < 0 = loss
    n_eff: complex
    x: np.ndarray             # float64 (n,) [m]
    y: np.ndarray
    weights: np.ndarray       # float64 (n,) [m^2]
    ex: np.ndarray            # complex128 (n,) [V/m]
    ey: np.ndarray
    ez: np.ndarray
    hx: np.ndarray            # [A/m]
    hy: np.ndarray
    hz: np.ndarray
    eps_xx: np.ndarray        # complex128 (n,) relative permittivity at the wavelength
    eps_yy: np.ndarray
    eps_zz: np.ndarray
    cells: np.ndarray         # int64 (n,) the window cell ix * ny + iy, or the triangle, holding each point

    @property
    def e(self) -> np.ndarray:
        """Complex (3, n) E_x, E_y, E_z [V/m]."""
        return np.stack([self.ex, self.ey, self.ez])

    @property
    def h(self) -> np.ndarray:
        """Complex (3, n) H_x, H_y, H_z [A/m]."""
        return np.stack([self.hx, self.hy, self.hz])


def real_part_note(component, peak_real, peak, text='') -> str:
    """What a read of the real part `component` must say when it is negligible beside the whole phasor component, else
    ''."""
    if component not in (*E_NAMES, *H_NAMES) or not peak > 0.0 or peak_real >= NEGLIGIBLE_REAL_SHARE * peak:
        return ''
    return (f"'{component}' is the real part of a complex mode field and nearly zero here (peak {peak_real:.2g}, "
            f"modulus {peak:.3g}{text}): a mode of a lossless guide has E_z and H_z 90 degrees out of phase with the other "
            f"components. Read '{component}_im' or '{component}_abs' (live, or stored by the study setting stored_fields), "
            'and take overlap integrals from Results.mode_fields')


class _ModePoints:
    """x, y, weights, cells of the points and read(mode) -> {name: complex (n,)}; material(omega) -> (eps (3, n), mu (3,
    n)) as the solve used them."""

    def mode_fields(self, mode, number) -> ModeFields:
        """ModeFields of a solved mode."""
        eps, _mu = self.material(mode.omega)
        return ModeFields(mode=int(number), wavelength=2.0 * math.pi * C0 / mode.omega, beta=complex(mode.beta),
                          n_eff=complex(mode.n_eff), x=self.x, y=self.y, weights=self.weights, cells=self.cells,
                          eps_xx=eps[0], eps_yy=eps[1], eps_zz=eps[2], **self.read(mode))

    def group_index(self, mode) -> float:
        """Group index from the stored energy (module header); NaN for a mode that carries no power
        or sits in the absorbing layer (_no_energy)."""
        if self._no_energy(mode):
            return math.nan
        fields, omega = self.read(mode), float(mode.omega)
        if omega not in self._slopes:
            above, below = (scale * np.real(self.material(scale * omega)[0])
                            for scale in (1.0 + ENERGY_RELATIVE_STEP, 1.0 - ENERGY_RELATIVE_STEP))
            self._slopes[omega] = (above - below) / (2.0 * ENERGY_RELATIVE_STEP)
        slope = self._slopes[omega]
        mu = np.real(self.material(omega)[1])
        density = sum(EPS0 * slope[axis] * np.abs(fields[name]) ** 2 for axis, name in enumerate(E_NAMES))
        density = density + sum(MU0 * mu[axis] * np.abs(fields[name]) ** 2 for axis, name in enumerate(H_NAMES))
        return C0 * 0.25 * float(np.sum(self.weights * density)) / mode.power


    @staticmethod
    def _no_energy(mode) -> bool:
        """Whether the window holds no meaningful energy of the mode: no power, or a share in the layer outside it."""
        return abs(mode.power) < 0.5 or mode.pml_fraction > LAYER_SHARE


class GridModePoints(_ModePoints):
    """Cell centres of the window of a tensor grid. point_materials_at(omega) -> cross_section_modes.ModePointMaterials;
    omega: a frequency they will be read at, centres: (x, y) of the full grid [m], window: its slices, wrap_factors: of
    a Bloch axis."""

    def __init__(self, point_materials_at, omega, centres, window, wrap_factors=(1.0, 1.0)):
        self._point_materials_at, self._window, self._wrap = point_materials_at, tuple(window), wrap_factors
        self._materials, self._slopes = {}, {}
        points = self._points(float(omega))
        area = points.centre_area[self._window]
        self._kept = area > 0.0   # not the image cells beyond a wall
        x, y = np.meshgrid(centres[0][window[0]], centres[1][window[1]], indexing='ij')
        self.x, self.y = x[self._kept], y[self._kept]
        self.weights = points.layout.mirror_factor * area[self._kept]
        self.cells = np.flatnonzero(self._kept.ravel())

    def _points(self, omega):
        if omega not in self._materials:
            self._materials[omega] = self._point_materials_at(omega)
        return self._materials[omega]

    def material(self, omega):
        points = self._points(omega)
        centre, z_centre = points.centre_factor[:, None], points.z_centre_factor[:, None]
        eps = np.stack([points.cell_eps_xx * centre, points.cell_eps_yy * centre, points.cell_eps_zz * z_centre])
        mu = points.cell_mu * (np.stack([centre, centre, z_centre]) if points.maps_mu else np.ones((3, 1, 1)))
        return tuple(values[(slice(None), *self._window)][:, self._kept] for values in (eps, mu))

    def on(self, mask) -> np.ndarray:
        """Bool (n,): the points in a full-grid bool (nx, ny) cell mask."""
        return np.asarray(mask, dtype=bool)[self._window].ravel()[self.cells]

    def group_index(self, mode) -> float:
        """Group index from the stored energy of the grid's own field points, where that relation is exact."""
        if self._no_energy(mode):
            return math.nan
        omega, step = float(mode.omega), ENERGY_RELATIVE_STEP
        points = self._points(omega)
        if omega not in self._slopes:   # d(omega eps) / d omega; the shifted materials (7 complex arrays each) are dropped
            above, below = (self._point_materials_at(scale * omega) for scale in (1.0 + step, 1.0 - step))
            self._slopes[omega] = {
                name: np.real((1.0 + step) * getattr(above, name) - (1.0 - step) * getattr(below, name)) / (2.0 * step)
                for name in ('eps_x_faces', 'eps_y_faces', 'eps_z_centres')}
        slope, centre_area = self._slopes[omega], points.layout.centre_area
        # a mirror plane's own face points (half weight) lie on the ghost cell before the window, which has no area
        window = tuple(slice(part.start - int(part.start > 0 and not np.any(np.take(centre_area, part.start - 1, axis))),
                             part.stop) for axis, part in enumerate(self._window))

        def at_points(factor, *axes):   # mu means of the cells beside a point
            mu = np.real(points.cell_mu)
            for axis in axes:
                mu = 0.5 * (mu + np.concatenate((np.take(mu, range(1, mu.shape[axis]), axis),
                                                 np.take(mu, [-1], axis)), axis))
            return mu * (np.real(factor)[:, None] if points.maps_mu else 1.0)

        # the mode's own areas: a mirror plane of the other parity counts the points on it differently
        corners = np.outer(mode.x_face_area.sum(axis=1), mode.y_face_area.sum(axis=0)) / centre_area.sum()
        terms = ((EPS0 * slope['eps_x_faces'], mode.ex, mode.x_face_area),
                 (EPS0 * slope['eps_y_faces'], mode.ey, mode.y_face_area),
                 (EPS0 * slope['eps_z_centres'], mode.ez, centre_area),
                 (MU0 * at_points(points.centre_factor, 1), mode.hx, mode.y_face_area),
                 (MU0 * at_points(points.face_factor, 0), mode.hy, mode.x_face_area),
                 (MU0 * at_points(points.z_face_factor, 0, 1), mode.hz, corners))
        energy = sum(float(np.sum((weight * np.abs(field) ** 2 * area)[window])) for weight, field, area in terms)
        return C0 * 0.25 * points.layout.mirror_factor * energy / mode.power

    def read(self, mode) -> dict:
        points = self._points(mode.omega)
        (periodic_x, periodic_y), (wrap_x, wrap_y) = points.periodic, self._wrap
        factor = points.centre_factor[:, None]
        fields = {
            'ex': _divided(to_centres(points.eps_x_faces * mode.ex, 0, periodic_x, wrap_x), points.cell_eps_xx * factor),
            'ey': _divided(to_centres(points.eps_y_faces * mode.ey, 1, periodic_y, wrap_y), points.cell_eps_yy * factor),
            'ez': mode.ez, 'hx': to_centres(mode.hx, 1, periodic_y, wrap_y),
            'hy': to_centres(mode.hy, 0, periodic_x, wrap_x),
            'hz': to_centres(to_centres(mode.hz, 0, periodic_x, wrap_x), 1, periodic_y, wrap_y)}
        return {name: np.asarray(values[self._window][self._kept], dtype=np.complex128)
                for name, values in fields.items()}


def _divided(values, by):
    """values / by, 0 where by is 0 (a conductor)."""
    return np.divide(values, by, out=np.zeros(values.shape, dtype=np.complex128), where=by != 0)


class TriangleModePoints(_ModePoints):
    """Quadrature points (degree QUADRATURE_DEGREE) on the window elements of a FEMModeLayout outside conductors.
    materials_at(omega) -> FEMModeMaterials."""

    def __init__(self, layout, materials_at):
        mesh = layout.mesh
        elements = layout.nedelec.elements
        self._layout = layout_on_elements(layout, elements[mesh.pml_faces[elements] == 0])
        self._samples = _mode_samples(self._layout.nedelec, self._layout.lagrange, degree=QUADRATURE_DEGREE)
        self._materials_at, self._materials, self._slopes = materials_at, {}, {}
        weights = self._samples.weights
        self.x, self.y = self._samples.points[..., 0].ravel(), self._samples.points[..., 1].ravel()
        self.weights = float(layout.mirror_factor) * weights.ravel()
        self._elements = self._layout.nedelec.elements
        self.cells = np.repeat(self._elements.astype(np.int64), weights.shape[1])

    def on(self, mask) -> np.ndarray:
        """Bool (n,): the points in a bool per-element mask of the whole mesh."""
        return np.asarray(mask, dtype=bool)[self.cells]

    def material(self, omega):
        if omega not in self._materials:
            self._materials[omega] = self._materials_at(omega)
        materials, per = self._materials[omega], self._samples.weights.shape[1]
        eps, mu = (np.stack([np.repeat(np.asarray(values, dtype=np.complex128)[self._elements], per)
                             for values in columns])
                   for columns in ((materials.eps_xx, materials.eps_yy, materials.eps_zz), (materials.mu,) * 3))
        return eps, mu

    def read(self, mode) -> dict:
        if mode.omega not in self._materials:
            self._materials[mode.omega] = self._materials_at(mode.omega)
        permeability = sample_permeability(self._layout, self._materials[mode.omega].mu, mode.omega, self._samples)
        fields = _sample_fields(self._layout, mode.coefficients, mode.beta, mode.omega, permeability, self._samples)
        return {name: values.ravel() for name, values in fields.items()}
