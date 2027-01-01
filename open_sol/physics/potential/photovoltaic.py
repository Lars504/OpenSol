"""Impressed volume currents and the effect of light on a crystal's currents, on the element meshes of electric_currents
(solver_fem.py) and electric_currents_transient (solver_transient_fem.py): J = (sigma_dc + s I) E + dD/dt + J_0 + b I,
with I [W/m^2] the intensity of the light, b [A/W] its bulk photovoltaic coefficient (the vector photovoltaic_x / _y /
_z on the model axes; axisymmetric: x is r, y is z), s [S m/W] the photoconductivity and J_0 [A/m^2] the
impressed_current features. numpy only; imports no solver.

-div J = q gives int (sigma + s I) grad V . grad v = int q v + int J_i . grad v with J_i = J_0 + b I: its load is
+int J_i . grad v, its reactions carry it through an electrode. J_i does the work -int J_i . E on the field; the heat
is (sigma + s I) E^2. An open slab: E(t) = -(b I / (sigma + s I)) (1 - exp(-t (sigma + s I) / eps)).

Intensity from several lights adds up (no interference between them). Each drive is a shape per element times its
waveform (left-continuous at ideal edges, as every drive of the transient solver); the light of a coupling (slot
light_intensity) is one of them."""
from collections import namedtuple

import numpy as np

PHOTOVOLTAIC_ARRAYS = ('photovoltaic_x', 'photovoltaic_y', 'photovoltaic_z')
PHOTOCONDUCTIVITY_ARRAY = 'photoconductivity'
LIGHT_ARRAYS = (*PHOTOVOLTAIC_ARRAYS, PHOTOCONDUCTIVITY_ARRAY)
# each array is allocated by the material property of its name
OPTIONAL_LIGHT_SCHEMA = {name: (0.0, (name,)) for name in LIGHT_ARRAYS}
LIGHT_INTENSITY_SLOT = 'light_intensity'       # I [W/m^2] per element
LIGHT_INTENSITY_FEATURE = 'light_intensity'
IMPRESSED_CURRENT_FEATURE = 'impressed_current'
MODE_LIGHT_COUPLING = 'em_modes_currents_light'   # the coupling filling the slot (coupling.definitions_mode_light)

# An impressed current density and its load: int J_i . grad v (n_dofs,) and J_i (n_elements, d), host float64
ImpressedPoint = namedtuple('ImpressedPoint', 'load current')


class CurrentDrive:
    """One impressed_current feature (prescribed (n_elements, d) [A/m^2]) or one light (intensity (n_elements,)
    [W/m^2]), each x level(t) of its waveform (None: 1). Filled by ImpressedCurrents, at level 1: `current` J_0 or b I
    (n_elements, d), its `load` (on the first point()) and `photo` the conductivity s I (n_elements,) (None: 0
    everywhere)."""

    def __init__(self, name, prescribed=None, intensity=None, waveform=None):
        self.name = name
        self.prescribed, self.intensity = prescribed, intensity
        self.waveform = waveform
        self.current = self.load = self.photo = None

    def level(self, time) -> float:
        return 1.0 if self.waveform is None else float(self.waveform.at(time))


class ImpressedCurrents:
    """The impressed currents and lights of a solver. `material(name)` gives a host float64 material array or None where
    it is not allocated, `load(J)` the full-numbering int J . grad v (point() only), `unmapped()` the elements of an
    infinite-element layer (bool) or None. `light` is the drive of the LIGHT_INTENSITY_SLOT (intensity None before a
    transfer)."""

    def __init__(self, n_elements, dimensions, label, material, unmapped, window, load=None):
        self.n_elements, self.dimensions = int(n_elements), int(dimensions)
        self._label, self._material, self._load, self._unmapped = label, material, load, unmapped
        self._window = window
        self.features = []
        self.light = CurrentDrive(f"the '{LIGHT_INTENSITY_SLOT}' of a coupling")
        self._stale = True

    def __bool__(self) -> bool:
        return bool(self.features) or self.light.intensity is not None

    # --- inputs ---
    def add_current(self, name, mask, components, waveform=None) -> CurrentDrive:
        """J_0 [A/m^2] of an impressed_current feature: one number or per-element array per model axis on the masked
        elements."""
        current = np.zeros((self.n_elements, self.dimensions))
        for axis, component in enumerate(components[:self.dimensions]):
            current[:, axis] = self._masked(mask, component)
        if not np.isfinite(current).all():
            raise ValueError(f"{self._label()}: impressed current '{name}' is not finite in some element")
        return self._add(CurrentDrive(name, prescribed=current, waveform=waveform))

    def add_light(self, name, mask, intensity, waveform=None) -> CurrentDrive:
        """I [W/m^2] of a light_intensity feature (number or per-element array) on the masked elements."""
        return self._add(CurrentDrive(name, waveform=waveform, intensity=checked_intensity(
            self._masked(mask, intensity), self.n_elements, f"{self._label()} light '{name}'")))

    def inject(self, intensity) -> bool:
        """The slot's intensity (replaces the last one); False when it is the same."""
        intensity = checked_intensity(intensity, self.n_elements, f"{self._label()}: source '{LIGHT_INTENSITY_SLOT}'")
        if self.light.intensity is not None and np.array_equal(intensity, self.light.intensity):
            return False
        self.light.intensity = intensity
        self._stale = True
        return True

    def _masked(self, mask, values) -> np.ndarray:
        from ...core.backend import to_host
        values = np.asarray(to_host(values), dtype=np.float64)
        filled = np.zeros(self.n_elements)
        filled[mask] = values if values.ndim == 0 else values.reshape(-1)[mask]
        return filled

    def _add(self, drive) -> CurrentDrive:
        self.features.append(drive)
        self._stale = True
        return drive

    def changed(self) -> None:
        """The material coefficients or the geometry changed: currents, loads and conductivities are made anew."""
        self._stale = True

    def drives(self) -> list:
        return self.features if self.light.intensity is None else [*self.features, self.light]

    # --- what the solver reads ---
    def driven_elements(self):
        """(n_elements,) bool: where a drive gives a current at level 1 (None: nowhere)."""
        self.refresh()
        currents = [drive.current for drive in self.drives() if drive.current is not None]
        return np.any([current.any(axis=1) for current in currents], axis=0) if currents else None

    def refresh(self) -> None:
        """The currents and conductivities at level 1 of the present materials; raises on non-finite or negative
        coefficients and where an infinite-element layer is reached."""
        if not self._stale:
            return
        columns = [self._coefficient(name) for name in PHOTOVOLTAIC_ARRAYS[:self.dimensions]]
        vector = (None if all(column is None for column in columns) else
                  np.stack([np.zeros(self.n_elements) if column is None else column for column in columns], axis=1))
        photo = self._coefficient(PHOTOCONDUCTIVITY_ARRAY)
        if photo is not None and (photo < 0.0).any():
            raise ValueError(f'{self._label()}: {PHOTOCONDUCTIVITY_ARRAY} is negative in some element')
        unmapped = self._unmapped()
        for drive in self.drives():
            if drive.intensity is None:
                current = np.where(self._window[:, None], drive.prescribed, 0.0)
            else:
                current = None if vector is None else vector * drive.intensity[:, None]
                drive.photo = None if photo is None else self._kept(photo * drive.intensity, drive, unmapped)
            drive.current = None if current is None else self._kept(current, drive, unmapped)
            drive.load = None
        self._stale = False

    def _coefficient(self, name):
        values = self._material(name)
        if values is None:
            return None
        values = np.where(self._window, values, 0.0)
        if not np.isfinite(values).all():
            raise ValueError(f'{self._label()}: {name} is not finite in some element')
        return values if values.any() else None

    def _kept(self, values, drive, unmapped):
        """`values`, None where they are 0 everywhere; refused in the infinite-element layer."""
        if not values.any():
            return None
        if unmapped is not None and values[unmapped].any():
            raise NotImplementedError(f"{self._label()}: '{drive.name}' drives a current or a conductivity inside the "
                                      'infinite-element layer, which is not mapped: keep it in the modelled region')
        return values

    def _level(self, drive, time) -> float:
        level = drive.level(time)
        if drive.intensity is not None and level < 0.0:
            raise ValueError(f"{self._label()}: the waveform of light '{drive.name}' is {level:g} at t = {time:.6g} s: "
                             'an intensity cannot be negative')
        return level

    def _current_levels(self, time) -> list:
        self.refresh()
        levels = ((drive, self._level(drive, time)) for drive in self.drives() if drive.current is not None)
        return [(drive, level) for drive, level in levels if level != 0.0]

    def current(self, time=0.0):
        """J_i (n_elements, d) of all the drives at `time` (None: 0 everywhere)."""
        levels = self._current_levels(time)
        return sum(level * drive.current for drive, level in levels) if levels else None

    def point(self, time):
        """The ImpressedPoint at `time` (None: 0 everywhere), from a load kept per drive."""
        levels = self._current_levels(time)
        if not levels:
            return None
        for drive, _ in levels:
            if drive.load is None:
                drive.load = self._load(drive.current)
        return ImpressedPoint(sum(level * drive.load for drive, level in levels),
                              sum(level * drive.current for drive, level in levels))

    def intensity(self, time=0.0):
        """I (n_elements,) [W/m^2] of all the lights at `time` (None: dark)."""
        levels = ((drive, self._level(drive, time)) for drive in self.drives() if drive.intensity is not None)
        parts = [level * drive.intensity for drive, level in levels if level != 0.0]
        return sum(parts) if parts else None

    def photo_levels(self, time=0.0) -> tuple:
        """((index in drives(), level), ...) of the lights that add a conductivity at `time`; () in the dark."""
        self.refresh()
        levels = ((index, self._level(drive, time)) for index, drive in enumerate(self.drives())
                  if drive.photo is not None)
        return tuple((index, level) for index, level in levels if level != 0.0)

    def photoconductivity(self, levels):
        """sum level s I (n_elements,) [S/m] of photo_levels, None without."""
        drives = self.drives()
        return sum(level * drives[index].photo for index, level in levels) if levels else None

    def breakpoints(self, t0, t1) -> np.ndarray:
        """Corners of the waveforms in (t0, t1]."""
        parts = [drive.waveform.breakpoints(t0, t1) for drive in self.drives() if drive.waveform is not None]
        return np.concatenate(parts) if parts else np.zeros(0)

    # --- a saved state: the transferred intensity (the features are the model's) ---
    def state(self):
        return None if self.light.intensity is None else self.light.intensity.copy()

    def restore(self, intensity) -> None:
        self.light.intensity = None if intensity is None else intensity.copy()
        self._stale = True


def checked_intensity(values, n_elements, label) -> np.ndarray:
    """Host float64 copy of an intensity [W/m^2], one finite value >= 0 per element."""
    from ...core.backend import to_host
    if tuple(values.shape) != (n_elements,):
        raise ValueError(f'{label}: an intensity of shape {tuple(values.shape)}, expected ({n_elements},) (W/m^2 per '
                         'element, same mesh)')
    values = np.array(to_host(values), dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ValueError(f'{label}: the light intensity must be finite and >= 0 in every element')
    return values
