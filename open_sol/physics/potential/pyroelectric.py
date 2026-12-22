"""Pyroelectric polarisation of the electric physics: P = p dT per element, p [C/(m^2 K)] the material vector
pyroelectric_x / _y / _z on the model axes (r, z on an axisymmetric mesh: x is r, y is z) and dT = T - T_ref [K] from
the 'temperature_rise' slot (coupling heat_electric_pyroelectric) plus the temperature_change features: the names, the
static polarisation (electrostatics on element meshes, solver_fem.py) and PyroelectricDrive, the polarisation in time of
electric_currents_transient (solver_transient_fem.py). numpy only; imports no solver.

D = eps0 eps E + P, so int eps grad V . grad v = int rho v + int P . grad v: the load of a polarisation is
+int P . grad v (bound charge -div P) and D, reactions and electrode charges include it. In time the charge vector is
Q = C phi - b with b = int P . grad v; the terminal currents read dQ/dt, a shorted plate I = p A dT/dt.

In time only changes of P drive currents: the state at the first step is screened (its bound charge compensated). The
transferred dT is a sample per coupling step; a jump of P at a transfer would put the whole charge into one sub-step, so
P runs linearly from its present value to the new target over the next interval of the same length as the one since the
transfer before (at least the current step): the current is p dT/dt one interval late, and its time integral is exactly
the change of P."""
from collections import namedtuple

import numpy as np

PYROELECTRIC_ARRAYS = ('pyroelectric_x', 'pyroelectric_y', 'pyroelectric_z')
# each component is allocated by the material property of its name
OPTIONAL_PYROELECTRIC_SCHEMA = {name: (0.0, (name,)) for name in PYROELECTRIC_ARRAYS}
TEMPERATURE_RISE_SLOT = 'temperature_rise'   # dT = T - T_ref [K] per element
PYROELECTRIC_COUPLING = 'heat_electric_pyroelectric'   # the coupling filling it (coupling.definitions_pyroelectric)
TEMPERATURE_CHANGE_FEATURE = 'temperature_change'
STEP_ROUNDING = 1e-6   # x the step: a ramp end this close to the step's end lies on it (t + dt rounding)

# A polarisation and its load: int P . grad v (n_dofs,) and P (n_elements, d), host float64
PolarisationPoint = namedtuple('PolarisationPoint', 'load polarisation')


def pyroelectric_vector(materials, dimensions, label, window=None):
    """p (n_elements, dimensions) [C/(m^2 K)] of a material grid on the host (0 off the bool `window`), None when no
    in-plane component is allocated; ValueError on a non-finite value."""
    from ...core.backend import to_host
    allocated = materials.property_names()
    names = PYROELECTRIC_ARRAYS[:dimensions]
    if not any(name in allocated for name in names):
        return None
    columns = [np.asarray(to_host(getattr(materials, name)), dtype=np.float64).reshape(-1) if name in allocated
               else None for name in names]
    count = next(column.size for column in columns if column is not None)
    vector = np.stack([np.zeros(count) if column is None else column for column in columns], axis=1)
    if window is not None:
        vector[~window] = 0.0
    if not np.isfinite(vector).all():
        raise ValueError(f'{label}: a pyroelectric coefficient is not finite in some element')
    return vector


def checked_polarisation(vector, rise, label, unmapped=None):
    """P = p dT (n_elements, d) of p (n_elements, d) and dT (n_elements,); None when it is 0 everywhere. ValueError on
    non-finite values; NotImplementedError in the `unmapped` elements (an infinite-element layer: stretched medium)."""
    polarisation = vector * rise[:, None]
    if not np.isfinite(polarisation).all():
        raise ValueError(f'{label}: the pyroelectric polarisation p dT is not finite (a non-finite temperature change)')
    if not polarisation.any():
        return None
    if unmapped is not None and polarisation[unmapped].any():
        raise NotImplementedError(f'{label}: a pyroelectric polarisation inside the infinite-element layer is not '
                                  'mapped (keep pyroelectric materials in the modelled region)')
    return polarisation


def checked_rise(array, n_elements, label) -> np.ndarray:
    """Host float64 copy of a dT array of the slot, one finite value per element."""
    from ...core.backend import to_host
    if tuple(array.shape) != (n_elements,):
        raise ValueError(f"{label}: source '{TEMPERATURE_RISE_SLOT}' of shape {tuple(array.shape)}, expected "
                         f'({n_elements},) (T - T_ref per element, same mesh)')
    rise = np.array(to_host(array), dtype=np.float64)
    if not np.isfinite(rise).all():
        raise ValueError(f"{label}: source '{TEMPERATURE_RISE_SLOT}' has non-finite values (a diverging heat solve?)")
    return rise


class TemperatureChange:
    """One temperature_change feature of the transient solver: dT(t) = rise x level(t), rise (n_elements,) [K], level =
    waveform.at(t) (1 without a waveform); `point` its PolarisationPoint at level 1 (None: no polarisation)."""

    def __init__(self, name, rise, waveform=None):
        self.name = name
        self.rise = rise
        self.waveform = waveform
        self.point = None

    def level(self, time) -> float:
        return 1.0 if self.waveform is None else float(self.waveform.at(time))


def _blend(theta, first, second):
    """(1 - theta) first + theta second of two PolarisationPoints (None: 0)."""
    if first is second or theta >= 1.0:
        return second
    if theta <= 0.0:
        return first
    parts = [(weight, point) for weight, point in ((1.0 - theta, first), (theta, second)) if point is not None]
    if not parts:
        return None
    return PolarisationPoint(*(sum(weight * point[part] for weight, point in parts) for part in (0, 1)))


class PyroelectricDrive:
    """P(t) of a transient solver: the ramp of the transferred dT plus the temperature_change features (module header).
    `vector()` gives p (n_elements, d) or None, `load(P)` the full-numbering int P . grad v, `check(p, dT)` P or None
    (checked_polarisation). begin(t) sets the state at the first step, advance(t, dt) takes the transfers and material
    changes since the last step (before its sub-steps), evaluate(t) the PolarisationPoint (None: 0)."""

    def __init__(self, vector, load, check):
        self._vector, self._load, self._check = vector, load, check
        self.features = []
        self.reset()

    def reset(self) -> None:
        """Before the first step (a rerun transfers the initial temperature again)."""
        self._p = None
        self._stale = True          # p or a feature changed: the points are not of the present p
        self._rise = None           # the last transferred dT (None: none yet, dT = 0)
        self._first = None          # the first one, until begin (the initial state)
        self._pending = False       # a transfer since the last advance
        self._received = 0.0        # start of the step that took the last transfer [s]
        self._ends = (None, None)   # PolarisationPoints at the ramp's ends
        self._window = (0.0, 0.0)   # its times [s]

    def add(self, feature) -> TemperatureChange:
        self.features.append(feature)
        self._stale = True
        return feature

    def inject(self, rise) -> None:
        """The transferred dT (checked_rise, owned): the target from the next step on."""
        if self._first is None and self._rise is None:
            self._first = rise
        self._rise = rise
        self._pending = True

    def materials_changed(self) -> None:
        self._stale = True

    def _point(self, rise):
        if rise is None or self._p is None:
            return None
        polarisation = self._check(self._p, rise)
        return None if polarisation is None else PolarisationPoint(self._load(polarisation), polarisation)

    def _refresh(self) -> None:
        self._p = self._vector()
        for feature in self.features:
            feature.point = self._point(feature.rise)
        self._stale = False

    def begin(self, t) -> None:
        """The state of the first step at t: the first transferred temperature; a later one is the first target."""
        self._refresh()
        start = self._point(self._first)
        self._ends = (start, start)
        self._window = (t, t)
        self._received = t
        self._pending = self._rise is not self._first
        self._first = None

    def advance(self, t, dt) -> None:
        """Take a transfer or a change of p since the last step into the ramp from the present value, before the
        sub-steps over [t, t + dt]."""
        if not (self._pending or self._stale):
            return
        start = self._ramp(t)
        if self._stale:
            self._refresh()
        end = t + max(dt, t - self._received) if self._pending else max(self._window[1], t + dt)
        if abs(end - (t + dt)) <= STEP_ROUNDING * dt:
            end = t + dt
        if self._pending:
            self._received = t
        self._ends = (start, self._point(self._rise))
        self._window = (t, end)
        self._pending = False

    def _ramp(self, t):
        start, end = self._window
        theta = 1.0 if t >= end else max(0.0, (t - start) / (end - start))
        return _blend(theta, *self._ends)

    def evaluate(self, t):
        """PolarisationPoint of P at t, None where it is 0."""
        total = self._ramp(t)
        for feature in self.features:
            if feature.point is None:
                continue
            level = feature.level(t)
            if level == 0.0:
                continue
            scaled = PolarisationPoint(level * feature.point.load, level * feature.point.polarisation)
            total = scaled if total is None else PolarisationPoint(total.load + scaled.load,
                                                                   total.polarisation + scaled.polarisation)
        return total

    def breakpoints(self, t0, t1) -> np.ndarray:
        """The features' waveform corners in (t0, t1] and the end of a ramp inside it."""
        parts = [feature.waveform.breakpoints(t0, t1) for feature in self.features if feature.waveform is not None]
        end, slack = self._window[1], STEP_ROUNDING * (t1 - t0)
        if self._ends[0] is not self._ends[1] and t0 + slack < end < t1 - slack:
            parts.append(np.array([end]))
        return np.concatenate(parts) if parts else np.zeros(0)

    def state(self) -> dict:
        """Host copies for solution_state (the features' points follow from p)."""
        return {'rise': None if self._rise is None else self._rise.copy(),
                'ends': tuple(copied_point(point) for point in self._ends), 'window': self._window,
                'received': self._received, 'pending': self._pending}

    def restore(self, state) -> None:
        self._rise = None if state['rise'] is None else state['rise'].copy()
        self._first = self._rise   # of a state saved before the first step
        self._ends = tuple(copied_point(point) for point in state['ends'])
        self._window = tuple(state['window'])
        self._received = state['received']
        self._pending = state['pending']
        self._stale = True   # p of the restored materials


def copied_point(point):
    return None if point is None else PolarisationPoint(point.load.copy(), point.polarisation.copy())


def polarisation_rate(new, old, older, scale, weight, weight_previous, dt):
    """(d/dt int P . grad v (n_dofs,), dP/dt (n_elements, d)) of a step by its scheme, scale P_n+1 - (weight P_n +
    weight_previous P_n-1) / dt, from PolarisationPoints (None: 0); None when all are 0."""
    terms = [(factor, point) for factor, point in ((scale, new), (-weight / dt, old), (-weight_previous / dt, older))
             if factor and point is not None]
    if not terms:
        return None
    return PolarisationPoint(*(sum(factor * point[part] for factor, point in terms) for part in (0, 1)))
