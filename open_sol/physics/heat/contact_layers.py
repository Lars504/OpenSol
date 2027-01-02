"""Thermal contact layers (thin film / contact resistance R [m^2 K / W] between two touching parts) of the finite-volume
heat solver, and the temperature-dependent conductance law both heat solvers (finite volumes, finite elements) share.

A layer lies on grid faces between a cell inside and a cell outside a selected object. With the half-cell resistances
r = d / k (d the distance centre to face) the heat through a face of area A is
    Q = (T_l - T_u) A / (r_l + R + r_u),
the flux q = Q / A is continuous and T jumps by q R across the face: T_l* = T_l - q r_l, T_u* = T_u + q r_u (exact for a
1D layered body on any cell widths). No unknown is added and the operator stays symmetric with zero row sums.

R(T) is evaluated per face at the mean interface temperature T_m = (T_l* + T_u*) / 2. Steady solves are Newton rounds of
nonlinear.StateSolveMixin (ContactTerm): with q = h(T) J, J the jump, the matrix holds the symmetric part h_k J and the
rest J_k h'(T_k) (T - T_k) is solved with it through one number z per face, as heat that leaves one side and enters the
other. Transient steps run the same rounds.

Phonon radiation q = A_K (T_l*^4 - T_u*^4) is a layer of h = A_K (T_l*^2 + T_u*^2)(T_l* + T_u*), exact at the solution
and 4 A_K T^3 at one temperature. h needs both face temperatures."""
import copy
import math

import numpy as np

from ...core.backend import to_host
from ...core.fv_diffusion import DiffusionSystem
from .nonlinear import StateTerm, largest_share, slope_of

SHARE_HALVINGS = 60      # of a Newton step that leaves the range of a law
LEAST_FALL = 0.1         # T > 0 of such a law falls at most to this share of itself in a round
SHARE_BISECTIONS = 40    # for the point of a step where the law carries the flux of the linear solve


class ContactLaw:
    """Conductance h(T) [W/(m^2 K)] of a contact layer whose resistance follows the interface temperature:
    conductance(T) takes and returns float64 numpy arrays; `label` names the layer in the error of a value that is not
    finite and > 0. The law is called with the entries `points` makes of the temperatures on both faces."""

    positive = False   # the law holds for T > 0 only

    def __init__(self, conductance, label):
        self._conductance = conductance
        self.label = str(label)

    def __call__(self, temperature) -> np.ndarray:
        temperature = np.asarray(temperature, dtype=np.float64)
        with np.errstate(all='ignore'):   # judged below
            values = np.asarray(self._conductance(temperature))
        if np.iscomplexobj(values):
            raise RuntimeError(f'{self.label}: the contact conductance evaluated to complex values')
        values = np.broadcast_to(values.astype(np.float64, copy=False), temperature.shape)
        wrong = ~(np.isfinite(values) & (values > 0.0))
        if wrong.any():
            at = temperature[wrong]
            raise RuntimeError(f'{self.label}: the contact resistance must stay finite and > 0, but the conductance '
                               f'1 / R evaluates to {values[wrong][0]:.4g} W/(m^2 K) at an interface temperature of '
                               f'{at[0]:.6g} K (interface temperatures {temperature.min():.6g} to '
                               f'{temperature.max():.6g} K): check the expression in that range')
        return values

    def usable(self, temperature) -> tuple:
        """(h with 1 where the law gives no finite value > 0, bool where it does) of any temperatures."""
        with np.errstate(all='ignore'):
            values = np.broadcast_to(np.asarray(self._conductance(temperature)), temperature.shape)
        good = np.isfinite(values) & (np.imag(values) == 0.0) & (np.real(values) > 0.0)
        return np.where(good, np.real(values), 1.0), good

    def slope(self, temperature) -> np.ndarray:
        """dh / dT [W/(m^2 K^2)] by each entry of `points`; 0 where the law ends within the step of the difference."""
        with np.errstate(all='ignore'):
            slope = np.asarray(slope_of(self._conductance, temperature))
        return np.where(np.isfinite(slope), np.real(slope), 0.0) * np.ones(temperature.shape)

    @staticmethod
    def points(first, second) -> np.ndarray:
        """The temperatures h depends on, from those on the two sides of each face: their mean."""
        return 0.5 * (first + second)


class PhononRadiationLaw(ContactLaw):
    """h = A (T_1^2 + T_2^2)(T_1 + T_2) of the flux A (T_1^4 - T_2^4), A [W/(m^2 K^4)] > 0 (module header); called with
    the temperatures of one side, then of the other."""

    positive = True

    def __init__(self, coefficient, label):
        self.coefficient = float(coefficient)
        self.label = str(label)
        if not (math.isfinite(self.coefficient) and self.coefficient > 0.0):
            raise ValueError(f'{self.label}: the phonon radiation coefficient must be finite and > 0, got '
                             f'{coefficient!r}')

    def __call__(self, temperature) -> np.ndarray:
        first, second = np.split(np.asarray(temperature, dtype=np.float64), 2)
        coldest = min(first.min(), second.min())
        if not coldest > 0.0:
            raise RuntimeError(f'{self.label}: an interface temperature reached {coldest:.4g} K, but heat carried by '
                               'phonons goes with T^4 and needs T > 0: start from a T0 near the final temperatures, '
                               'shorten the time step, or draw less heat')
        return self._value(first, second)

    def _value(self, first, second) -> np.ndarray:
        return self.coefficient * (first * first + second * second) * (first + second)

    def usable(self, temperature) -> tuple:
        first, second = np.split(temperature, 2)
        good = (first > 0.0) & (second > 0.0)
        return np.where(good, self._value(first, second), 1.0), good

    def slope(self, temperature) -> np.ndarray:
        first, second = np.split(temperature, 2)
        squares, total = first * first + second * second, first + second
        return self.coefficient * np.concatenate([squares + 2.0 * first * total, squares + 2.0 * second * total])

    @staticmethod
    def points(first, second) -> np.ndarray:
        return np.concatenate([first, second])


class ContactTerm(StateTerm):
    """A contact layer with a law in the Newton rounds (module header). The site has sides() -> the
    temperatures [K] on the two sides of each face, write(h) and add_inflow(flux, load): heat [W/m^2] that crosses from
    the first to the second side beside h J."""

    radiating = False
    subject = 'at a contact layer whose resistance follows it'
    advice = 'check R_c or k_film for a jump, or for a resistance that rises so fast that no steady state exists'

    runaway = ('the contact resistance rises so fast with the temperature that the heat through the layer warms it '
               'without end. Send less heat through it, improve the cooling beside it, or check R_c or k_film')

    def __init__(self, site, law):
        super().__init__(site, law)
        self.label = law.label
        self.coldest = self.lowest = math.inf   # of a law that needs T > 0: of the last solve, of the loop

    def restart(self) -> None:
        super().restart()
        self.lowest = math.inf

    def read(self) -> tuple:
        first, second = self.site.sides()
        solved, self.solved_jump = self.law.points(first, second), first - second
        self.solved = solved
        largest, high = max(float(np.max(np.abs(solved))), 1e-300), float(np.max(solved))
        if self.law.positive:
            self.coldest = float(np.min(solved))
            self.lowest = min(self.lowest, self.coldest)
        change = math.inf
        if self.point is not None and self.coldest > 0.0:   # a solve that left T <= 0 is no solution
            # beside the change what the flux misses of the law there, as a temperature: a resistance that jumps can
            # hold the interface at the jump, where its tangent carries any flux
            values, good = self.law.usable(solved)
            missed = np.max(np.where(good, np.abs(values / self.h * self.solved_jump - self.solved_jump
                                                  - self._crossing), largest))
            change = max(float(np.max(np.abs(solved - self.point))), min(float(missed), largest)) / largest
        return change, float(np.min(solved)), high

    def linearise(self) -> None:
        if self.point is None:
            self.point, self.jump = self.solved, self.solved_jump
        else:
            share = self._share()
            point = self._between(self.point, self.solved, share)
            self.point = np.maximum(point, LEAST_FALL * self.point) if self.law.positive else point
            self.jump = self._between(self.jump, self.solved_jump, share)
        self.h, self._crossing = self.law(self.point), 0.0
        if self._started is None:
            self._started = self.h * self.jump
        self.unknowns = self.h.size
        slope = self.law.slope(self.point)
        self.heats = bool((slope < 0.0).any())   # the resistance rises with T: its own heat may outgrow what leaves
        self._weights = slope.reshape(-1, self.h.size) * self.jump / self.h
        self.site.write(self.h)

    @staticmethod
    def _between(start, end, share):
        return (start.reshape(-1, share.size) + share * (end - start).reshape(-1, share.size)).reshape(-1)

    def _share(self) -> np.ndarray:
        """How far each face goes from the last point to the solved temperatures: all the way, or to where the law
        carries the flux that the linear solve sends through the face. Across a constant flux that is the solution,
        where the tangent of a steep law shoots over by orders of magnitude. Never to where the law has no value."""
        flux = self.h * (self.solved_jump + self._crossing)

        def excess(share):
            values, good = self.law.usable(self._between(self.point, self.solved, share))
            return values * self._between(self.jump, self.solved_jump, share) - flux, good
        high = np.ones(flux.size)
        for _ in range(SHARE_HALVINGS):
            at_high, good = excess(high)
            if good.all():
                break
            high = np.where(good, high, 0.5 * high)
        low, at_low = np.zeros(flux.size), self.h * self.jump - flux
        crossed = at_low * at_high < 0.0
        if crossed.any():
            for _ in range(SHARE_BISECTIONS):
                middle = 0.5 * (low + high)
                value, good = excess(middle)
                before = crossed & good & (value * at_low > 0.0)
                low, high = np.where(before, middle, low), np.where(crossed & ~before, middle, high)
        return high

    def missed(self) -> float:
        values, good = self.law.usable(self.solved)
        actual = values * self.solved_jump
        return (largest_share(actual - self.h * (self.solved_jump + self._crossing), actual - self._started)
                if good.all() else math.inf)

    def response(self) -> np.ndarray:
        """J_k h'(T_k) (T - T_k) / h_k of the last solve [K]."""
        solved = self.law.points(*self.site.sides())
        return (self._weights * (solved - self.point).reshape(self._weights.shape)).sum(axis=0)

    def add_inflow(self, z, load) -> None:
        self._crossing = z
        self.site.add_inflow(self.h * z, load)

    def failure(self) -> str:
        if self.lowest > 0.0:
            return ''
        return (f'a temperature at a contact layer comes out as {self.lowest:.4g} K. More heat is drawn out of the '
                'colder part than can reach it (a phonon radiation contact carries at most A_K T^4 of its warm side): '
                'draw less heat, or raise A_K')


def constant_conductance(name, h) -> float:
    """h [W/(m^2 K)] as a float; ValueError unless finite and > 0."""
    value = float(h)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"heat '{name}': a contact layer needs a conductance h > 0 (k_film / d or 1 / R_c, both > 0), "
                         f'got {value!r}')
    return value


# ---- finite volumes ----
def _side(axis, start, stop, ndim):
    return tuple(slice(start, stop) if other == axis else slice(None) for other in range(ndim))


class _AxisFaces:
    """The layer faces normal to one axis: index tuples (backend int64) of the cells on both sides, and the slice of
    the layer's per-face host arrays. The face between cell i and i + 1 has index i + 1 among the axis' n + 1 faces:
    `upper` also indexes the (n + 1) face arrays."""

    __slots__ = ('axis', 'lower', 'upper', 'part')

    def __init__(self, axis, lower, upper, part):
        self.axis = axis
        self.lower = lower
        self.upper = upper
        self.part = part


class TensorContactLayer:
    """One contact layer on the faces of a tensor window. Host float64 arrays per face: orientation (+1: the lower cell
    is on the 'in' side, -1: the upper one), area, length_lower / length_upper (L of a half cell, resistance L / (2 k)),
    resistance R [m^2 K / W] in use (None until the first evaluation), the flux from the lower to the upper cell beside
    jump / R (`inflow`, rounds of a law; None: 0), and of the last assembly r_lower / r_upper
    [m^2 K / W] (0 on the side of a held cell: its value sits on the face), conducting."""

    def __init__(self, faces, orientation, h):
        self.faces = faces
        self.orientation = orientation
        self.count = orientation.size
        self.h = h
        self.geometry = None   # the FaceGeometry area / lengths belong to
        self.area = self.length_lower = self.length_upper = None
        self.resistance = self.inflow = None
        self.pending = True   # h is newer than resistance: evaluated by the next assembly
        self.r_lower = self.r_upper = self.conducting = None

    @property
    def follows_temperature(self) -> bool:
        return isinstance(self.h, ContactLaw)

    def gather(self, array, side) -> np.ndarray:
        """Host values of a window backend array at the cells of `side` ('lower' / 'upper') of every face."""
        parts = [to_host(array[getattr(faces, side)]) for faces in self.faces]
        return np.concatenate(parts)

    def state(self) -> dict:
        names = ('resistance', 'inflow', 'pending', 'r_lower', 'r_upper', 'conducting')
        return {name: getattr(self, name) for name in names}   # replaced, never written in place

    def restore(self, state) -> None:
        for name, value in state.items():
            setattr(self, name, value)


def _layer_faces(members, xp) -> tuple:
    """([_AxisFaces], int8 host orientation) of the interior faces between a cell inside and one outside a member mask
    (window bool backend arrays, one per selected object), each oriented out of the first member holding exactly one
    of its two cells."""
    ndim = members[0].ndim
    faces, orientations, start = [], [], 0
    for axis in range(ndim):
        below, above = _side(axis, 0, -1, ndim), _side(axis, 1, None, ndim)
        orientation = xp.zeros(members[0][below].shape, dtype=np.int8)
        for member in members:
            lower, upper = member[below], member[above]
            open_faces = (orientation == 0) & (lower != upper)
            orientation = xp.where(open_faces, xp.where(lower, np.int8(1), np.int8(-1)), orientation)
        index = xp.nonzero(orientation)
        count = int(index[0].size)
        if not count:
            continue
        upper = tuple(positions + 1 if other == axis else positions for other, positions in enumerate(index))
        faces.append(_AxisFaces(axis, index, upper, slice(start, start + count)))
        orientations.append(to_host(orientation[index]).astype(np.int8))
        start += count
    return faces, np.concatenate(orientations) if orientations else np.zeros(0, dtype=np.int8)


class ContactDiffusionSystem(DiffusionSystem):
    """DiffusionSystem of heat with contact layers between cells (without one: DiffusionSystem itself, bit-identical).

    An assembly with layers scales each layer face's area by s = r / (r + R), r the half-cell resistances the plain
    series formula puts on the face, so its conductance A / r becomes A / (r_l + R + r_u). Everything read later takes
    the kept face conductances (balance, held-region flows, full_operator, diagonal and capacity refreshes, flux at
    centres over the true areas). Re-assemblies run core's build_laplacian: the fused kernels hold no per-face
    factor."""

    _contact_layers = ()
    _contact_terms = ()

    def prepare(self, domain) -> None:
        super().prepare(domain)
        self._contact_layers = []
        self._contact_terms = []

    # --- set-up ---------------------------------------------------------------
    def add_contact_layer(self, members, h) -> int:
        """Layer of conductance h (a number > 0 or a ContactLaw) on the interior faces of the outlines of the window
        bool masks `members` (one per object, in the order that orients the faces); returns its handle. ValueError when
        no such face exists or another layer has one of them; faces beside a non-conducting cell carry no heat and drop
        out at each assembly."""
        xp = self.xp
        members = [xp.asarray(member, dtype=bool) for member in members]
        if not members or any(member.shape != tuple(self.window_shape) for member in members):
            raise ValueError(f'{self.label()}: contact layer masks must be window arrays of shape '
                             f'{tuple(self.window_shape)}, one per object')
        if self.wrap_sign and any(bool(xp.any(member[:, -1] != member[:, 0])) for member in members):
            raise NotImplementedError(f'{self.label()}: a contact layer would lie on the seam of the angle wrap (an '
                                      'object ends exactly where the last and the first angle cell meet): shift the '
                                      "domain's angle_min so that the seam runs through one material")
        faces, orientation = _layer_faces(members, xp)
        if not orientation.size:
            raise ValueError(f'{self.label()}: a contact layer selects no boundary inside the domain (its objects fill '
                             'no cell, or their outline lies on the domain edge): select an object that touches '
                             'another part, on a mesh that resolves it')
        layer = TensorContactLayer(faces, orientation, h)
        identity = self._face_identities(layer)
        for other in self._contact_layers:
            shared = np.intersect1d(identity, self._face_identities(other)).size
            if shared:
                raise ValueError(f'{self.label()}: two contact layers share {shared} cell face(s) (e.g. the common '
                                 'boundary of two selected objects): one layer per boundary')
        self._contact_layers.append(layer)
        self.operator_dirty = True
        return len(self._contact_layers) - 1

    def _face_identities(self, layer) -> np.ndarray:
        """Unique int64 number of each layer face: axis x cells + the flat index of its upper cell."""
        return np.concatenate([
            faces.axis * self.n_window + np.ravel_multi_index(tuple(to_host(index) for index in faces.upper),
                                                              self.window_shape)
            for faces in layer.faces])

    def set_contact_conductance(self, handle, h) -> None:
        """New conductance (a number > 0 or a ContactLaw) of an add_contact_layer handle: used by the next assembly."""
        layer = self._contact_layers[handle]
        layer.h = h
        layer.pending = True
        layer.inflow = None
        self.mark_coefficients_changed()

    @property
    def has_contact_layers(self) -> bool:
        return bool(self._contact_layers)

    @property
    def contacts_follow_temperature(self) -> bool:
        return any(layer.follows_temperature for layer in self._contact_layers)

    def contacts_radiate_at(self, reference) -> bool:
        """Whether every phonon radiation layer has both faces at `reference` [K], where h = 4 A_K T^3 is the slope of
        its flux (True without such a layer)."""
        return all(np.allclose(self._interface_points(layer, reference), reference, rtol=1e-6)
                   for layer in self._contact_layers if layer.follows_temperature and layer.h.positive)

    # --- assembly ---------------------------------------------------------------
    def _fused_pattern(self) -> bool:
        return not self._contact_layers and super()._fused_pattern()

    def assemble(self, c_xx, c_yy, c_xy, bcs, reference, capacity_over_dt=None, c_zz=None,
                 check_anchors: bool = True) -> None:
        """DiffusionSystem.assemble with the layers' resistance in series on their faces."""
        arguments = (c_xx, c_yy, c_xy, bcs, reference, capacity_over_dt, c_zz, check_anchors)
        if not self._contact_layers:
            super().assemble(*arguments)
            return
        if (self.dimensions == 2 and c_xy is not None and (self.cross_term_dirty or self._kxy_active)
                and bool(self.xp.any(c_xy))):
            raise NotImplementedError(f'{self.label()}: a contact layer needs a conductivity tensor along the grid '
                                      'axes (xy component 0): the cross flux of the cells around a face would '
                                      'bypass it')
        if self.held_wall is not None or self._insulated_wall_test is not None or self.apertures is not None:
            raise NotImplementedError(f'{self.label()}: contact layers cannot be combined with cut cells '
                                      '(conformal_boundaries): switch it off')
        coefficients = (c_xx, c_yy) if self.dimensions == 2 else (c_xx, c_yy, c_zz)
        plain = self._geometry
        layered = copy.copy(plain)
        layered.area_factors = tuple(
            factors if extra is None else factors + (extra,)
            for factors, extra in zip(plain.area_factors, self._area_scales(coefficients, float(reference))))
        self._geometry = layered
        try:
            super().assemble(*arguments)
        finally:
            self._geometry = plain   # flux densities divide by the true areas

    def _area_scales(self, coefficients, reference) -> list:
        """Per axis None or the (n + 1 along it) window array of the layer faces' area factor s, 1 elsewhere."""
        scales = [None] * self.dimensions
        for layer in self._contact_layers:
            if layer.geometry is not self._geometry:
                self._measure(layer)
            series = self._set_half_cells(layer, coefficients)
            if layer.pending:
                h = (layer.h(self._interface_points(layer, reference)) if layer.follows_temperature
                     else np.full(layer.count, float(layer.h)))
                layer.resistance, layer.pending = 1.0 / h, False
            scale = np.where(layer.conducting, series / (layer.r_lower + layer.r_upper + layer.resistance), 1.0)
            for faces in layer.faces:
                if scales[faces.axis] is None:
                    shape = tuple(count + (axis == faces.axis) for axis, count in enumerate(self.window_shape))
                    scales[faces.axis] = self.xp.ones(shape, dtype=self.dtype)
                scales[faces.axis][faces.upper] = self.xp.asarray(scale[faces.part], dtype=self.dtype)
        return scales

    def _measure(self, layer) -> None:
        """The faces' areas and the half-cell lengths on both sides, from the window's FaceGeometry."""
        xp, geometry = self.xp, self._geometry
        area, lower, upper = (np.empty(layer.count) for _ in range(3))
        for faces in layer.faces:
            axis, part = faces.axis, faces.part
            face_shape = tuple(count + (other == axis) for other, count in enumerate(self.window_shape))
            area[part] = 1.0
            for factor in geometry.area_factors[axis]:
                area[part] *= to_host(xp.broadcast_to(factor, face_shape)[faces.upper])
            inner_shape = tuple(count - (other == axis) for other, count in enumerate(self.window_shape))
            for target, lengths in zip((lower, upper), geometry.link_lengths(axis)):
                target[part] = to_host(xp.broadcast_to(lengths, inner_shape)[faces.lower])
        layer.area, layer.length_lower, layer.length_upper, layer.geometry = area, lower, upper, geometry

    def _set_half_cells(self, layer, coefficients) -> np.ndarray:
        """Store r_lower / r_upper / conducting of this assembly's coefficients; returns the resistance the plain
        series formula puts on each face (fv_diffusion_3d._series_link: both half cells, the free one alone beside a
        held cell). A face between two held cells keeps the layer alone (both values sit on it)."""
        values = {}
        for side in ('lower', 'upper'):
            values[side] = np.concatenate([to_host(coefficients[faces.axis][getattr(faces, side)]).astype(np.float64)
                                           for faces in layer.faces])
        k_lower, k_upper = values['lower'], values['upper']
        held = self._held_cells
        held_lower, held_upper = ((layer.gather(held, side) for side in ('lower', 'upper')) if held is not None
                                  else (np.zeros(layer.count, dtype=bool),) * 2)
        r_lower = layer.length_lower / (2.0 * np.where(k_lower > 0.0, k_lower, 1.0))
        r_upper = layer.length_upper / (2.0 * np.where(k_upper > 0.0, k_upper, 1.0))
        only_lower, only_upper = held_lower & ~held_upper, held_upper & ~held_lower
        layer.conducting = (((k_lower > 0.0) | only_lower) & ((k_upper > 0.0) | only_upper) & (layer.area > 0.0))
        if not layer.conducting.any():
            raise ValueError(f'{self.label()}: a contact layer selects no boundary between two conducting parts (its '
                             'outline lies on the domain edge or beside a material of k = 0, where no heat crosses): '
                             'select an object that touches another conducting one')
        series = np.where(only_lower, r_upper, np.where(only_upper, r_lower, r_lower + r_upper))
        layer.r_lower = np.where(held_lower, 0.0, r_lower)
        layer.r_upper = np.where(held_upper, 0.0, r_upper)
        return series

    # --- interface temperatures and results --------------------------------------
    def _face_flux(self, layer) -> tuple:
        """(unknown in the lower, in the upper cells, flux density from the lower to the upper cell) per face, float64,
        with the resistances of the last assembly (0 beside a non-conducting cell)."""
        lower = layer.gather(self.unknown2d, 'lower').astype(np.float64)
        upper = layer.gather(self.unknown2d, 'upper').astype(np.float64)
        if layer.r_lower is None or layer.resistance is None:
            return lower, upper, None
        beside = 0.0 if layer.inflow is None else layer.inflow * layer.resistance
        flux = np.where(layer.conducting, (lower - upper + beside)
                        / (layer.r_lower + layer.r_upper + layer.resistance), 0.0)
        return lower, upper, flux

    def contact_sides(self, layer, reference) -> tuple:
        """(T_l*, T_u*) [K] per face; before the first assembly those of the two cells."""
        lower, upper, flux = self._face_flux(layer)
        if flux is not None:
            lower, upper = lower - flux * layer.r_lower, upper + flux * layer.r_upper
        return reference + lower, reference + upper

    def _interface_points(self, layer, reference) -> np.ndarray:
        """The temperatures [K] the layer's law depends on (ContactLaw.points): T_m, or T_l* and T_u*."""
        return layer.h.points(*self.contact_sides(layer, reference))

    def contact_terms(self, heat) -> list:
        """The ContactTerm of every layer whose law follows the temperature."""
        layers = [layer for layer in self._contact_layers if layer.follows_temperature]
        if [(term.site.layer, term.law) for term in self._contact_terms] != [(layer, layer.h) for layer in layers]:
            self._contact_terms = [ContactTerm(CellFaceSite(heat, layer), layer.h) for layer in layers]
        return self._contact_terms

    def contact_layer_totals(self, handle) -> tuple:
        """(heat flow [W; planar 2D: per metre of depth; axisymmetric: the whole ring] out of the 'in' side,
        area-weighted mean jump T_in - T_out [K] over the conducting faces) at the current unknown, with the
        coefficients and resistances of the assembly it was solved with (a k(T) update after the solve waits)."""
        layer = self._contact_layers[handle]
        _, _, flux = self._face_flux(layer)
        if flux is None:
            raise RuntimeError(f'{self.label()}: contact_layer_totals reads the last assembly, and there is none yet')
        outward = layer.orientation * flux * layer.area
        conducting_area = float(np.sum(layer.area[layer.conducting]))
        jump = flux if layer.inflow is None else flux - layer.inflow
        return (float(np.sum(outward)),
                float(np.sum(layer.orientation * jump * layer.area * layer.resistance)) / conducting_area)


    def contact_layer_reached_faces(self, handle) -> set:
        """The outer window faces the rim of a layer touches (x_lo, ...), over its conducting faces: a mirror plane
        there continues the layer into its image."""
        layer = self._contact_layers[handle]
        reached = set()
        for faces in layer.faces:
            keep = layer.conducting[faces.part]
            for axis, count in enumerate(self.window_shape):
                if axis == faces.axis:
                    continue
                index = to_host(faces.lower[axis])[keep]
                reached.update(f"{'xyz'[axis]}_{end}" for end, edge in (('lo', 0), ('hi', count - 1))
                               if np.any(index == edge))
        return reached

    # --- snapshot solutions ---------------------------------------------------------
    def solution_state(self) -> dict:
        state = super().solution_state()
        if self._contact_layers:
            state['contacts'] = [layer.state() for layer in self._contact_layers]
        return state

    def restore_solution(self, state) -> None:
        super().restore_solution(state)
        if 'contacts' in state:
            for layer, layer_state in zip(self._contact_layers, state['contacts']):
                layer.restore(layer_state)


class CellFaceSite:
    """The faces of a TensorContactLayer of `heat` (HeatPhysics) for a ContactTerm."""

    def __init__(self, heat, layer):
        self.heat, self.layer = heat, layer

    def sides(self) -> tuple:
        self.heat._current_rise()   # the system reads the unknown
        return self.heat.system.contact_sides(self.layer, self.heat.T0)

    def write(self, h) -> None:
        layer, resistance = self.layer, 1.0 / h
        layer.inflow = None
        if layer.pending or not np.array_equal(resistance, layer.resistance):
            layer.resistance, layer.pending = resistance, False
            self.heat.system.mark_coefficients_changed()

    def add_inflow(self, flux, load) -> None:
        layer, system = self.layer, self.heat.system
        layer.inflow = flux
        crossing = np.where(layer.conducting, layer.area * flux * layer.resistance
                            / (layer.r_lower + layer.r_upper + layer.resistance), 0.0)
        for faces in layer.faces:   # of one axis a cell has one face on each side
            heat = system.xp.asarray(crossing[faces.part])
            for cells, sign in ((faces.lower, -1.0), (faces.upper, 1.0)):
                load[system.xp.ravel_multi_index(cells, system.window_shape)] += sign * heat
