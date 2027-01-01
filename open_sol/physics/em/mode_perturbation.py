"""What a solved em_modes mode does to, and feels from, the cells of its cross-section: its light intensity per cell
(em_modes_currents_light) and its first-order index change by a change of the permittivity (feature index_shift), on
grids and triangles. Host numpy; no solve."""
# Intensity: I = (eps0 c / 2) sum_i n_i |E_i|^2, n_i = Re sqrt(eps_ii): the power flux of a plane wave with the local
# field, for which photovoltaic and absorption coefficients are measured (absorbed power density = alpha I). The flux
# S_z of a mode leaves out the field along the guide and is no measure of the local field of a confined mode.
# Shift: d beta = omega eps0 / (4 P) int sum_i d eps_ii |E_i|^2 dA (P the mode's power), d n_eff = d beta c / omega.
# Grid: E_x / E_y lie on the faces across which they are normal and the solve takes eps there as the width-weighted mean
# of the two cells, so the derivative to the eps of one cell is its area times the mean of |E|^2 over its two faces
# (exact for the discrete problem without subpixel smoothing and PML). The intensity needs E inside the cell: the mean
# of D = eps_face E over the faces, divided by the cell's eps.
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import C0, EPS0, TRIANGLE_MESH
from .cross_section_modes import to_centres
from .fem_modes import _sample_fields, sample_permeability

COMPONENTS = ('ex', 'ey', 'ez')
SHIFT_ARRAYS = ('eps_xx', 'eps_yy', 'eps_r')   # the MaterialGrid array of each component
_MIN_POWER = 1e-3        # [W]: an evanescent mode carries none


def solved_mode(physics, number):
    """Mode `number` (1-based) of the last solve; ValueError when there is none or it carries no power."""
    if not 1 <= number <= len(physics.modes):
        raise ValueError(f"em_modes '{physics.name}': mode {number} was not found ({len(physics.modes)} mode(s)): "
                         'raise n_modes, set n_eff_guess near it, or choose another mode')
    mode = physics.modes[number - 1]
    if abs(mode.power) < _MIN_POWER:
        raise ValueError(f"em_modes '{physics.name}': mode {number} is evanescent (it carries no power): choose a "
                         'guided mode')
    return mode


def mode_intensity(physics, number) -> np.ndarray:
    """I [W/m^2] of mode `number` at 1 W per cell or element (host float64, the shape of the MaterialGrid): the cell
    mean (grids: the cell centre), 0 in conductors and in the absorbing layer. Reads the materials the mode was solved
    with: call it before they change."""
    mode = solved_mode(physics, number)
    if physics.domain.grid_kind == TRIANGLE_MESH:
        layout, materials = physics._solve_layout, physics._solved_materials
        areas, squares = _element_squares(layout, mode, materials.mu)
        eps = (materials.eps_xx, materials.eps_yy, materials.eps_zz)
        elements = layout.nedelec.elements
        intensity = np.zeros(layout.mesh.n_elements)
        intensity[elements] = sum(_index(eps[axis][elements]) * squares[axis] for axis in range(3)) / areas
        intensity[layout.mesh.pml_faces != 0] = 0.0
    else:
        points = physics.point_materials()
        layout, (wrap_x, wrap_y) = points.layout, physics.wrap_factors
        fields = (_divided(to_centres(points.eps_x_faces * mode.ex, 0, layout.x.periodic, wrap_x), points.cell_eps_xx),
                  _divided(to_centres(points.eps_y_faces * mode.ey, 1, layout.y.periodic, wrap_y), points.cell_eps_yy),
                  mode.ez)
        eps = (points.cell_eps_xx, points.cell_eps_yy, points.cell_eps_zz)
        values = sum(_index(values) * np.abs(field) ** 2 for values, field in zip(eps, fields))
        intensity = np.zeros(values.shape)
        window = physics.domain.physical_window()
        intensity[window] = values[window]
    return 0.5 * EPS0 * C0 / abs(mode.power) * intensity


def index_weights(physics, number) -> np.ndarray:
    """Host float64 (3, *MaterialGrid shape): d n_eff per unit change of eps_xx, eps_yy, eps_zz of each cell; mirror
    images counted."""
    mode = solved_mode(physics, number)
    if physics.domain.grid_kind == TRIANGLE_MESH:
        layout = physics._solve_layout
        _, squares = _element_squares(layout, mode, physics._solved_materials.mu)
        weights = np.zeros((3, layout.mesh.n_elements))
        weights[:, layout.nedelec.elements] = squares
        weights[:, layout.mesh.pml_faces != 0] = 0.0
        factor = layout.mirror_factor
    else:
        layout = physics.point_materials().layout
        squares = (to_centres(np.abs(mode.ex) ** 2, 0, layout.x.periodic),
                   to_centres(np.abs(mode.ey) ** 2, 1, layout.y.periodic), np.abs(mode.ez) ** 2)
        window = physics.domain.physical_window()
        weights = np.zeros((3, *mode.ez.shape))
        for axis, values in enumerate(squares):
            weights[axis][window] = (values * layout.centre_area)[window]
        factor = mode.mirror_factor
    return 0.25 * C0 * EPS0 * factor / mode.power * weights


def _element_squares(layout, mode, mu):
    """(areas (m,) [m^2], int |E_i|^2 dA (3, m)) of the layout's elements."""
    permeability = sample_permeability(layout, mu, mode.omega)
    fields = _sample_fields(layout, mode.coefficients, mode.beta, mode.omega, permeability)
    weights = layout.samples.weights
    return weights.sum(axis=1), np.stack([(np.abs(fields[name]) ** 2 * weights).sum(axis=1) for name in COMPONENTS])


def _index(eps):
    return np.real(np.sqrt(np.asarray(eps, dtype=np.complex128)))


def _divided(values, by):
    """values / by, 0 where by is 0 (a conductor)."""
    return np.divide(values, by, out=np.zeros(values.shape, dtype=np.complex128), where=by != 0)


class IndexShiftMonitor:
    """First-order index shift of one mode while the model moves on (stationary and time_dependent studies, where the
    modes are solved once): one sum over the cells per step, only after a coupling wrote a permittivity. The reference
    is the permittivity of the solve."""

    def __init__(self, physics, mode_number=1):
        if getattr(physics, 'bend', None) is not None:
            raise ValueError('index_shift needs a straight guide: the first-order sum has no bend metric')
        self.physics, self.mode_number = physics, int(mode_number)
        self.clear()

    def clear(self):
        """A new run on the same solver."""
        self.times, self.values = [], []
        self._weights = self._reference = self._shift = None
        self._serial = None

    def record(self, physics):
        """The modes were solved (also a wavelength of a frequency_domain study): new weights and reference."""
        if self.mode_number > len(physics.modes):   # the solve warned; shift() is NaN
            self._weights = self._reference = None
        else:
            self._weights = index_weights(physics, self.mode_number)
            self._reference = self._permittivity()
        self._shift, self._serial = None, None

    def _permittivity(self):
        materials = self.physics.domain.materials
        return [np.array(to_host(getattr(materials, name)), dtype=np.float64) for name in SHIFT_ARRAYS]

    def shift(self) -> float:
        """d n_eff of the present permittivity; NaN without the mode."""
        if self._weights is None:
            return math.nan
        serial = self.physics.permittivity_writes
        if self._shift is None or serial != self._serial:
            self._shift = float(sum(np.vdot(weights, values - reference) for weights, values, reference
                                    in zip(self._weights, self._permittivity(), self._reference)))
            self._serial = serial
        return self._shift

    def follow(self, t):
        """One point of the time series; the last one of a repeated time holds (fixed-point iterations)."""
        value = self.shift()
        if self.times and self.times[-1] == t:
            self.values[-1] = value
        else:
            self.times.append(float(t))
            self.values.append(value)
