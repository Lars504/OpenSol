"""Thermal contact layers (thin film / contact resistance R [m^2 K / W] between two touching parts) of the finite-volume
heat solver, and the temperature-dependent conductance law both heat solvers (finite volumes, finite elements) share.

A layer lies on grid faces between a cell inside and a cell outside a selected object. With the half-cell resistances
r = d / k (d the distance centre to face) the heat through a face of area A is
    Q = (T_l - T_u) A / (r_l + R + r_u),
the flux q = Q / A is continuous and T jumps by q R across the face: T_l* = T_l - q r_l, T_u* = T_u + q r_u (exact for a
1D layered body on any cell widths). No unknown is added and the operator stays symmetric with zero row sums.

R(T) is evaluated per face at the mean interface temperature T_m = (T_l* + T_u*) / 2. Steady solves iterate T_m to a
fixed point (Anderson mixing; every round is a symmetric linear solve, which a Newton matrix with dR/dT would not be),
transient steps take R at the temperatures of the step's start (first order in the step, as k(T)).

Phonon radiation q = A_K (T_l*^4 - T_u*^4) is a layer of h = A_K (T_l*^2 + T_u*^2)(T_l* + T_u*), exact at the solution
and 4 A_K T^3 at one temperature. h needs both face temperatures. At a given flux and a cold far side a round maps ln h
to const - 3 ln h: it diverges alone, but it is linear in ln h, where Anderson mixing extrapolates it exactly. So with
such a layer the steady rounds mix ln h of every face, not the temperatures."""
import copy
import math

import numpy as np

from ...core.backend import to_host
from ...core.fv_diffusion import DiffusionSystem
from ...core.iteration_log import IterationStream

# largest relative change of an interface temperature between two rounds of a steady solve with R(T)
CONTACT_TOLERANCE = 1e-7
ANDERSON_DEPTH = 5        # of those rounds
LOG_STEP_LIMIT = 7.0      # largest change of ln h of a face per round of a T^4 law (a factor of 1000)
TEMPERATURE_FLOOR = 1e-3  # x the largest interface temperature: what such a round takes for a solved T <= 0


class ContactLaw:
    """Conductance h(T) [W/(m^2 K)] of a contact layer whose resistance follows the interface temperature:
    conductance(T) takes and returns float64 numpy arrays; `label` names the layer in the error of a value that is not
    finite and > 0. The law is called with the entries `points` makes of the temperatures on both faces."""

    logarithmic = False   # the steady fixed point mixes ln h (InterfaceTemperatures.evaluate)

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

    @staticmethod
    def points(first, second) -> np.ndarray:
        """The temperatures h depends on, from those on the two sides of each face: their mean."""
        return 0.5 * (first + second)


class PhononRadiationLaw(ContactLaw):
    """h = A (T_1^2 + T_2^2)(T_1 + T_2) of the flux A (T_1^4 - T_2^4), A [W/(m^2 K^4)] > 0 (module header); called with
    the temperatures of one side, then of the other."""

    logarithmic = True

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
        return self.coefficient * (first * first + second * second) * (first + second)

    @staticmethod
    def points(first, second) -> np.ndarray:
        return np.concatenate([first, second])


class AndersonMixer:
    """Anderson(depth) acceleration of a fixed point x = g(x) on the interface temperatures: update(x, g(x)) returns the
    next point (plain g(x) at the first call, after a reset or when the extrapolation leaves T > 0; positive False: x is
    any real vector)."""

    def __init__(self, depth=ANDERSON_DEPTH):
        self.depth = int(depth)
        self.reset()

    def reset(self) -> None:
        self._residuals = []
        self._images = []

    def update(self, point, image, positive=True) -> np.ndarray:
        residual = image - point
        self._residuals.append(residual)
        self._images.append(image)
        if len(self._residuals) > self.depth + 1:
            self._residuals.pop(0)
            self._images.pop(0)
        if len(self._residuals) < 2:
            return image
        residual_steps = np.diff(np.array(self._residuals), axis=0).T
        image_steps = np.diff(np.array(self._images), axis=0).T
        coefficients, *_ = np.linalg.lstsq(residual_steps, residual, rcond=None)
        mixed = image - image_steps @ coefficients
        if not (np.all(np.isfinite(mixed)) and (np.all(mixed > 0.0) or not positive)):
            self._residuals, self._images = [residual], [image]
            return image
        return mixed


class InterfaceTemperatures:
    """The interface temperatures the laws of one physics were last evaluated at (with a logarithmic law: the ln h
    used), and the Anderson history of the steady fixed point (one vector over every layer with a law: they interact
    through the solve)."""

    def __init__(self):
        self.point = None
        self.coldest = math.inf   # lowest temperature a T^4 law saw last (<= 0: that solve is no solution)
        self._mixer = AndersonMixer()

    def evaluate(self, laws, temperatures, keep_settled, accelerate) -> tuple:
        """(largest change of an interface temperature since the last evaluation over the largest temperature, inf
        before one; the new conductances per layer). temperatures: ContactLaw.points of each layer in the present
        solution. accelerate: at the Anderson point (rounds after the first of a steady solve; keep_settled False starts
        a new history). keep_settled: (change, None) where the change is <= CONTACT_TOLERANCE."""
        if any(law.logarithmic for law in laws):
            return self._evaluate_logarithmic(laws, temperatures, keep_settled, accelerate)
        temperature = np.concatenate(temperatures)
        change = self._change(temperature)
        if keep_settled and change <= CONTACT_TOLERANCE:
            return change, None
        point = self._advance(temperature, accelerate and keep_settled)
        return change, [law(part) for law, part in zip(laws, _split_like(point, temperatures))]

    def _evaluate_logarithmic(self, laws, temperatures, keep_settled, accelerate) -> tuple:
        """`evaluate` on ln h per face (module header). A relative change of h counts as a quarter of it in the warmer
        temperature of the face; a round whose solve left T <= 0 goes on from a small T > 0."""
        rounds = keep_settled and self.point is not None
        self.coldest = min(float(own.min()) for own in temperatures)
        if rounds and self.coldest <= 0.0:
            floor = TEMPERATURE_FLOOR * max(float(np.abs(own).max()) for own in temperatures)
            temperatures = [np.where(own > 0.0, own, floor) for own in temperatures]
        found = [law(own) for law, own in zip(laws, temperatures)]
        image, change = np.log(np.concatenate(found)), math.inf
        if self.point is not None and self.coldest > 0.0:   # else never settled
            warmer = np.concatenate([own.reshape(-1, conductance.size).max(axis=0)
                                     for own, conductance in zip(temperatures, found)])
            change = float(np.max(0.25 * np.abs(image - self.point) * warmer) / np.max(warmer))
        if keep_settled and change <= CONTACT_TOLERANCE:
            return change, None
        if accelerate and rounds:
            mixed = self._mixer.update(self.point, image, positive=False)
            self.point = np.clip(mixed, self.point - LOG_STEP_LIMIT, self.point + LOG_STEP_LIMIT)
            found = _split_like(np.exp(self.point), found)
        else:
            self._mixer.reset()
            self.point = image
        return change, found

    def _change(self, temperature) -> float:
        if self.point is None:
            return math.inf
        return float(np.max(np.abs(temperature - self.point)) / max(float(np.max(np.abs(temperature))), 1e-300))

    def _advance(self, temperature, accelerate) -> np.ndarray:
        """The next evaluation point from the temperatures the solve at the last point gave: these themselves, or
        (accelerate) their Anderson extrapolation; accelerate False starts a new history."""
        if not accelerate:
            self._mixer.reset()
        elif self.point is not None:
            temperature = self._mixer.update(self.point, temperature)
        self.point = np.array(temperature, dtype=np.float64)
        return self.point


def _split_like(vector, parts) -> list:
    """`vector` cut into pieces of the sizes of `parts`."""
    return np.split(vector, np.cumsum([part.size for part in parts])[:-1])


def contact_stream(name) -> IterationStream:
    """core.iteration_log stream of the steady R(T) rounds of heat physics `name`."""
    return IterationStream(f'{name}/contact', name, 'settling the temperature-dependent contact resistance',
                           'fixed point with Anderson mixing, one heat solve each',
                           'largest change of an interface temperature / largest temperature',
                           tolerance=CONTACT_TOLERANCE, solve_label='steady solve')


def contact_unconverged(name, iterations, interface) -> str:
    """The runtime warning of a steady R(T) loop that did not settle in `iterations` solves; RuntimeError where a T^4
    law (InterfaceTemperatures `interface`) was left with a temperature <= 0."""
    if interface.coldest <= 0.0:
        raise RuntimeError(f"heat '{name}': no steady state found in {iterations} solves: a temperature at a contact "
                           f'layer comes out as {interface.coldest:.4g} K. More heat is drawn out of the colder part '
                           'than can reach it (a phonon radiation contact carries at most A_K T^4 of its warm side): '
                           'draw less heat, or raise A_K')
    return (f"heat '{name}': the temperature-dependent contact resistance did not settle in {iterations} solves "
            f'(largest relative change of an interface temperature above {CONTACT_TOLERANCE:g}); the last solve is '
            'kept')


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
    resistance R [m^2 K / W] in use (None until the first evaluation), and of the last assembly r_lower / r_upper
    [m^2 K / W] (0 on the side of a held cell: its value sits on the face), conducting."""

    def __init__(self, faces, orientation, h):
        self.faces = faces
        self.orientation = orientation
        self.count = orientation.size
        self.h = h
        self.geometry = None   # the FaceGeometry area / lengths belong to
        self.area = self.length_lower = self.length_upper = None
        self.resistance = None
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
        names = ('resistance', 'pending', 'r_lower', 'r_upper', 'conducting')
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

    def prepare(self, domain) -> None:
        super().prepare(domain)
        self._contact_layers = []
        self._interface = InterfaceTemperatures()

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
        self._interface = InterfaceTemperatures()
        self.mark_coefficients_changed()

    @property
    def has_contact_layers(self) -> bool:
        return bool(self._contact_layers)

    @property
    def interface_temperatures(self) -> InterfaceTemperatures:
        return self._interface

    @property
    def contacts_follow_temperature(self) -> bool:
        return any(layer.follows_temperature for layer in self._contact_layers)

    def contacts_radiate_at(self, reference) -> bool:
        """Whether every phonon radiation layer has both faces at `reference` [K], where h = 4 A_K T^3 is the slope of
        its flux (True without such a layer)."""
        return all(np.allclose(self._interface_points(layer, reference), reference, rtol=1e-6)
                   for layer in self._contact_layers if layer.follows_temperature and layer.h.logarithmic)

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
        flux = np.where(layer.conducting, (lower - upper) / (layer.r_lower + layer.r_upper + layer.resistance), 0.0)
        return lower, upper, flux

    def _interface_mean(self, layer, reference) -> np.ndarray:
        """T_m = (T_l* + T_u*) / 2 [K] per face; before the first assembly the mean of the two cells."""
        lower, upper, flux = self._face_flux(layer)
        mean = 0.5 * (lower + upper)
        if flux is not None:
            mean = mean + 0.5 * flux * (layer.r_upper - layer.r_lower)
        return reference + mean

    def _interface_points(self, layer, reference) -> np.ndarray:
        """The temperatures [K] the layer's law depends on (ContactLaw.points): T_m, or T_l* and T_u*."""
        if not layer.h.logarithmic:
            return self._interface_mean(layer, reference)
        lower, upper, flux = self._face_flux(layer)
        if flux is not None:
            lower, upper = lower - flux * layer.r_lower, upper + flux * layer.r_upper
        return layer.h.points(reference + lower, reference + upper)

    def update_contacts(self, reference, keep_settled=False, accelerate=False) -> float:
        """Re-evaluate every law at the interface temperatures of the current unknown (accelerate: at their Anderson
        point, rounds after the first of a steady solve); marks the operator dirty where R changed. Returns the largest
        relative change since the last evaluation; keep_settled: nothing written at a change <= CONTACT_TOLERANCE, so
        the operator stays the solved one."""
        layers = [layer for layer in self._contact_layers if layer.follows_temperature]
        change, conductances = self._interface.evaluate(
            [layer.h for layer in layers], [self._interface_points(layer, reference) for layer in layers],
            keep_settled, accelerate)
        if conductances is None:
            return change
        for layer, conductance in zip(layers, conductances):
            resistance = 1.0 / conductance
            if layer.pending or not np.array_equal(resistance, layer.resistance):
                layer.resistance, layer.pending = resistance, False
                self.mark_coefficients_changed()
        return change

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
        return float(np.sum(outward)), float(np.sum(outward * layer.resistance)) / conducting_area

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
            state['contacts'] = ([layer.state() for layer in self._contact_layers], self._interface.point)
        return state

    def restore_solution(self, state) -> None:
        super().restore_solution(state)
        if 'contacts' in state:
            layers, self._interface.point = state['contacts']
            for layer, layer_state in zip(self._contact_layers, layers):
                layer.restore(layer_state)
