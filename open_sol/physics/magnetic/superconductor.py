"""E-J power-law superconductor of magnetic_fields_transient (2D, host numpy): the 'superconductor' feature's law and
its per-step terms in the A formulation.

Formulation: A_z (A_phi) as everywhere in the transient solver, the current density of a superconducting element J =
J(E) with E = -dA/dt (the BDF rate of the step: E = -(c0 A_n+1 - history) / dt, no gradient-potential term, so like
the eddy regions the region carries no imposed net current; a symmetric drive leaves it at 0). It replaces sigma E of
an eddy region in the residual (the term -int phi J(E) dV) with the tangent (c0 / dt) int dJ/dE phi phi dV. The A
formulation reuses the transient machinery unchanged (Newton, line search, held dofs, couplings, energies) and is
exact for in-plane fields with J along z, but carries no imposed net current; the 2D H formulation with transport
currents is the separate type magnetic_fields_h_transient (h_formulation.py, E(J) form of the same law). J(E) is evaluated at a degree-4 rule (6 points) since E is linear over a P1 element while J(E) is not.

Law: J = J_c sign(E) (|E| / E_c)^(1/n) for |E| >= E_0 = REGULARISATION E_c, below it the C1 cubic J = a E + b E^3
matching J and dJ/dE at E_0 (a = J_0 / E_0 (3 - 1/n) / 2, b = J_0 (1/n - 1) / (2 E_0^3), J_0 = J_c (E_0 / E_c)^(1/n);
dJ/dE >= J_0 / (n E_0) > 0: monotone, so the step's residual is the gradient of a convex functional). Loss: int J . E
dV per step (into eddy_energy / eddy_loss), the feature's cumulative energy and the energy of the last whole drive
period (the AC loss per cycle).

J_c, n and the normal-state resistivity rho_n (shared with the H formulations, SuperconductorRegion.law): numbers or
ElementValues (expressions of x, y(, z), the region's own element-mean B, t and state fields of other physics), J_c
times the field factor of an EllipticKim / the isotropic Kim field, or a CriticalCurrentTable J_c(B, angle, T). All
are read once per step at the B of the step start (a one-step lag: the tangent stays symmetric; first order in dt) and
at the other physics' last transferred state. rho_n conducts in parallel with the power law at the same E, J = J_c (E /
E_c)^(1/n) + E / rho_n, so J_c <= 0 (above the critical temperature) is the normal conductor E = rho_n J; without a
rho_n it is an error. The H formulations need E(J) of that sum: parallel_law."""
import math
from dataclasses import dataclass, field

import numpy as np

SUPERCONDUCTOR_FEATURE = 'superconductor'
REGULARISATION = 1e-3        # E_0 / E_c of the cubic below E_0
SUPERCONDUCTOR_RULE_DEGREE = 4
SUPERCONDUCTOR_SCALAR_KEYS = ('loss', 'energy', 'cycle_loss')
J_RATIO_LIMIT = 1e6          # |J| / J_c shown at most (also where J_c = 0: the normal state)
_SHARE_ITERATIONS = 100      # Newton of the current sharing (monotone from above; ~5 - 10 needed)
_ANGLE_PERIOD = 180.0
_SETTLE_ITERATIONS = 100     # of SuperconductorTerms.settle (bisection alone needs ~50)
_SETTLE_TOLERANCE = 1e-10    # net current of a piece / int |J| dA


def power_law_current(field_strength, critical_current, power_index, critical_field):
    """(J [A/m^2], dJ/dE [S/m]) of the regularised power law at E [V/m] (any shape) for J_c (broadcast), n and E_c
    (scalars)."""
    exponent = 1.0 / power_index
    knee = REGULARISATION * critical_field
    knee_current = critical_current * REGULARISATION ** exponent
    magnitude = np.abs(field_strength)
    above = magnitude >= knee
    safe = np.where(above, magnitude, knee)
    power = critical_current * (safe / critical_field) ** exponent
    linear = knee_current / knee * 0.5 * (3.0 - exponent)
    cubic = knee_current * (exponent - 1.0) / (2.0 * knee ** 3)
    current = np.where(above, np.sign(field_strength) * power, linear * field_strength + cubic * field_strength ** 3)
    slope = np.where(above, exponent * power / safe, linear + 3.0 * cubic * field_strength * field_strength)
    return current, slope


def parallel_law(magnitude, critical, power_index, critical_field, normal=None) -> tuple:
    """(rho = E / |J|, dE/d|J|) [Ohm m] of the power law E = E_c (|J| / J_c)^n at |J| (s,); with normal (s,) (rho_n,
    inf: none) of the superconductor and its normal state in parallel: s = J_s / J_c solves J_c s + (E_c / rho_n) s^n =
    |J|, E = E_c s^n (convex and increasing in s: Newton from the upper bound min(|J| / J_c, (|J| rho_n / E_c)^(1/n))
    falls monotonically). J_c = 0 needs a finite rho_n: then E = rho_n J. Overflow gives inf (the caller rejects it)."""
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        if normal is None:
            power = (magnitude / critical) ** (power_index - 1.0)
            resistivity = critical_field / critical * power
            return resistivity, power_index * resistivity
        shunt = critical_field / normal                     # E_c / rho_n [A/m^2]
        share = magnitude / critical
        shared = np.flatnonzero(shunt > 0.0)
        load, current_c, leak, index = magnitude[shared], critical[shared], shunt[shared], power_index[shared]
        value = np.fmin(np.where(current_c > 0.0, share[shared], np.inf), (load / leak) ** (1.0 / index))
        for _ in range(_SHARE_ITERATIONS):
            power = leak * value ** (index - 1.0)
            change = np.where(value > 0.0, (value * (current_c + power) - load) / (current_c + index * power), 0.0)
            value = np.maximum(value - change, 0.0)
            if not np.any(np.abs(change) > 1e-14 * value):   # (nan: the caller rejects it)
                break
        share[shared] = value
        power = share ** (power_index - 1.0)
        return (critical_field * power / (critical + shunt * power),
                power_index * critical_field * power / (critical + power_index * shunt * power))


def current_ratio(magnitude, critical) -> np.ndarray:
    """|J| / J_c, at most J_RATIO_LIMIT (which the normal state, J_c = 0, shows)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(magnitude > 0.0, magnitude / critical, 0.0)
    return np.minimum(ratio, J_RATIO_LIMIT)


def cycle_energies(ends, times, energies, period) -> np.ndarray:
    """Growth of a cumulative energy over the whole period before each time of `ends` (energies at the accepted step
    times, 0 at t = 0; linear in time between steps); 0 before one period has passed or without a period (None)."""
    ends = np.asarray(ends, dtype=np.float64)
    if period is None or not ends.size:
        return np.zeros(ends.size)
    times = np.concatenate(([0.0], times))
    energies = np.concatenate(([0.0], energies))
    growth = np.interp(ends, times, energies) - np.interp(ends - period, times, energies)
    return np.where(ends < period * (1.0 - 1e-9), 0.0, growth)


def cycle_energy(times, energies, period) -> float:
    """cycle_energies at the last step (0 without one)."""
    return float(cycle_energies(times[-1:], times, energies, period)[0]) if len(times) else 0.0


class ElementValue:
    """A feature value that changes from element to element or in time: expression (model.expressions.Expression) of
    the names a region's ElementNames give; nan and inf are an error."""

    def __init__(self, label, expression):
        self.label, self.expression = label, expression

    def __call__(self, names, count) -> np.ndarray:
        value = self.expression.evaluate({name: names[name] for name in self.expression.names if name in names})
        value = np.array(np.broadcast_to(np.asarray(value, dtype=np.float64), (count,)))
        if not np.all(np.isfinite(value)):
            raise ValueError(f'{self.label} = {self.expression.text!r} gives {value[~np.isfinite(value)][0]:g}. '
                             'A fractional power of a negative number is no number: write max(0, 1 - T / T_c)**1.5, '
                             'not (1 - T / T_c)**1.5')
        return value


@dataclass(eq=False)
class ElementNames:
    """The names the ElementValues of one region may use, over its elements: constants (parameters and coordinates),
    own (spelling -> 'B_x' / 'B_y' / 'B_z' / 'B_abs' of this physics' element-mean B) and references (names of other
    physics' state fields, in the order of the rows of `inputs`, which a coupling sets: coupling.material_update.
    FieldLawInputs)."""
    elements: np.ndarray                           # mesh elements of the region
    constants: dict = field(default_factory=dict)
    own: dict = field(default_factory=dict)
    references: tuple = ()
    inputs: np.ndarray = None                      # (references, elements), float64 host

    def set_inputs(self, values) -> None:
        self.inputs = values

    def at(self, mean_flux, time) -> dict:
        names = {**self.constants, 't': float(time)}
        for spelling, component in self.own.items():
            names[spelling] = (_magnitude(mean_flux) if component == 'B_abs' else
                               mean_flux[:, 'xyz'.index(component[-1])])
        if self.references:
            if self.inputs is None:
                raise RuntimeError(f"{', '.join(self.references)}: not handed over by its physics yet")
            names.update(zip(self.references, self.inputs))
        return names


def _magnitude(vectors) -> np.ndarray:
    return np.sqrt(np.einsum('sc,sc->s', vectors, vectors))


def _face_components(mean_flux, normals) -> tuple:
    """(B across the tape face along its normal, |B| along the face) of B (s, d) at the unit normals (d,) or (s, d)."""
    across = np.einsum('sc,sc->s', mean_flux, np.broadcast_to(normals, mean_flux.shape))
    return across, np.sqrt(np.maximum(np.einsum('sc,sc->s', mean_flux, mean_flux) - across * across, 0.0))


@dataclass(eq=False)
class EllipticKim:
    """J_c / J_c0 = (1 + sqrt((B_along / parallel)^2 + (B_across / across)^2))^-exponent of a tape: B split along and
    across its wide face; a field 0 drops its term."""
    normals: np.ndarray        # unit normal of the wide face, (d,) or (s, d)
    across: float              # [T]
    parallel: float            # [T]
    exponent: float = 1.0

    def factor(self, mean_flux) -> np.ndarray:
        across, along = _face_components(mean_flux, self.normals)
        scaled = [(part / scale) ** 2 for part, scale in ((across, self.across), (along, self.parallel)) if scale > 0.0]
        return (1.0 + np.sqrt(sum(scaled, np.zeros(across.size)))) ** -self.exponent


class CriticalCurrentTable:
    """J_c(|B|, angle, T) interpolated linearly in each variable between the rows (B [T], angle [deg], T [K], J_c
    [A/m^2]) of a full grid. angle: of B from the normal of the tape face (0: across it, 90: along it); a table up to 90
    deg holds for both sides, one beyond 90 deg (2D only) has the period 180 deg and counts from the normal (-sin a,
    cos a) towards the face direction (cos a, sin a). Outside the rows the end value is held; `beyond(text)` hears of
    it where that end value is not 0. temperature: a number, an ElementValue or None (one T in the table)."""

    def __init__(self, label, rows, normals, temperature=None, planar=True, beyond=None):
        rows = np.asarray(rows, dtype=np.float64)
        problem = table_problem(rows, planar)
        if problem is not None:
            raise ValueError(f'{label}: {problem}')
        self.label, self.normals, self.temperature, self.beyond = label, normals, temperature, beyond
        axes = [np.unique(rows[:, column]) for column in range(3)]
        order = np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))
        values = rows[order, 3].reshape([axis.size for axis in axes])
        self.signed = axes[1][-1] > 0.5 * _ANGLE_PERIOD
        if axes[2].size > 1 and temperature is None:
            raise ValueError(f'{label} has several temperatures: set temperature')
        if self.signed and axes[1][-1] < axes[1][0] + _ANGLE_PERIOD:   # the row one period on closes it
            axes[1] = np.append(axes[1], axes[1][0] + _ANGLE_PERIOD)
            values = np.concatenate([values, values[:, :1]], axis=1)
        self.axes = axes
        self.used = [column for column in range(3) if axes[column].size > 1]
        values = values[tuple(slice(None) if axis.size > 1 else 0 for axis in axes)]
        from scipy.interpolate import RegularGridInterpolator
        self._interpolate = (RegularGridInterpolator([axes[column] for column in self.used], values) if self.used
                             else None)
        self._constant = None if self.used else float(values)

    def __call__(self, mean_flux, names) -> np.ndarray:
        count = mean_flux.shape[0]
        if self._interpolate is None:
            return np.full(count, self._constant)
        points = np.empty((count, 3))
        points[:, 0] = _magnitude(mean_flux)
        if 1 in self.used:
            across, along = _face_components(mean_flux, self.normals)
            if self.signed:   # angle from the normal (-s, c) towards the face (c, s), one period up from the first row
                normals = np.broadcast_to(self.normals, mean_flux.shape)
                along = mean_flux[:, 0] * normals[:, 1] - mean_flux[:, 1] * normals[:, 0]
                angle = np.degrees(np.arctan2(along, across))
                points[:, 1] = self.axes[1][0] + np.mod(angle - self.axes[1][0], _ANGLE_PERIOD)
            else:
                points[:, 1] = np.degrees(np.arctan2(along, np.abs(across)))
        if 2 in self.used:
            points[:, 2] = (self.temperature(names, count) if callable(self.temperature) else self.temperature)
        held = points.copy()
        for column in self.used:
            axis = self.axes[column]
            np.clip(points[:, column], axis[0], axis[-1], out=held[:, column])
        values = self._interpolate(held[:, self.used])
        if self.beyond is not None:
            for column, (name, unit) in enumerate((('|B|', 'T'), ('the angle', 'deg'), ('the temperature', 'K'))):
                outside = (held[:, column] != points[:, column]) & (values != 0.0)
                if column in self.used and outside.any():
                    axis = self.axes[column]
                    self.beyond(f'{self.label}: {name} reaches {points[outside, column][0]:.4g} {unit}, outside its '
                                f'rows ({axis[0]:g} to {axis[-1]:g} {unit}); the value of the last row is held there')
        return values


def table_problem(rows, planar=True) -> str | None:
    """What is wrong with the rows of a CriticalCurrentTable, or None."""
    if rows.ndim != 2 or rows.shape[1] != 4 or not rows.shape[0]:
        return 'needs rows (B, angle, T, J_c)'
    if not np.all(np.isfinite(rows)):
        return 'its numbers must be finite'
    if rows[:, 0].min() < 0.0 or rows[:, 2].min() < 0.0 or rows[:, 3].min() < 0.0:
        return 'B, T and J_c must be >= 0'
    if rows[:, 1].min() < 0.0 or rows[:, 1].max() > (_ANGLE_PERIOD if planar else 0.5 * _ANGLE_PERIOD):
        return ('the angles must lie within 0 and 180 deg' if planar else
                'the angles must lie within 0 (across the face) and 90 deg (along it)')
    sizes = [np.unique(rows[:, column]).size for column in range(3)]
    if np.unique(rows[:, :3], axis=0).shape[0] != rows.shape[0]:
        return 'a point (B, angle, T) is given twice'
    if rows.shape[0] != math.prod(sizes):
        return (f'its rows must fill a grid: {sizes[0]} fields x {sizes[1]} angles x {sizes[2]} temperatures need '
                f'{math.prod(sizes)} rows, got {rows.shape[0]}')
    return None


@dataclass(eq=False)
class SuperconductorRegion:
    """One superconductor feature: its law parameters, the FEM element positions it covers (set at the build) and its
    loss records (per depth: x depth at the scalars)."""
    name: str
    mask: np.ndarray                 # host bool (n_elements,)
    critical_current: object         # J_c0 [A/m^2]: a number, an ElementValue or a CriticalCurrentTable
    power_index: object              # n: a number or an ElementValue
    critical_field: float            # E_c [V/m]
    kim_field: float                 # B_0 [T]; 0: J_c independent of B
    normal_resistivity: object = None   # rho_n [Ohm m] in parallel: a number, an ElementValue or None (none)
    elliptic: EllipticKim = None     # the field factor of a tape, instead of kim_field
    names: ElementNames = None       # what the ElementValues read (needed with one)
    reads: frozenset = frozenset()   # names of the physics whose state the law follows
    positions: np.ndarray = None     # positions among the solver's FEM elements
    shares: tuple = None             # of a homogenised winding, per element: (its conductor share, that x the factor
                                     # of the turn's J_c); None: the drawn elements are the conductor
    joined: bool = False             # A formulation: its separate pieces share one net current 0 (joined at their ends)
    loss: float = 0.0                # int J . E dV of the latest step [W] (x depth)
    energy: float = 0.0              # cumulative loss [J] (x depth)
    times: list = field(default_factory=list)      # accepted step times and the cumulative energy then
    energies: list = field(default_factory=list)

    def __post_init__(self):
        self.critical_field, self.kim_field = float(self.critical_field), float(self.kim_field)
        numbers = {name: float(value) for name in ('critical_current', 'power_index', 'normal_resistivity')
                   if not callable(value := getattr(self, name)) and value is not None}
        for name, value in numbers.items():
            setattr(self, name, value)
        if not all(math.isfinite(value) for value in (*numbers.values(), self.critical_field, self.kim_field)):
            raise ValueError(f"superconductor '{self.name}': the parameters must be finite")
        if not (numbers.get('critical_current', 1.0) > 0.0 and numbers.get('power_index', 1.0) >= 1.0
                and self.critical_field > 0.0 and self.kim_field >= 0.0
                and numbers.get('normal_resistivity', 1.0) > 0.0):
            raise ValueError(f"superconductor '{self.name}': needs critical_current_density > 0, power_index >= 1, "
                             'critical_field > 0, kim_field >= 0 and normal_resistivity > 0')
        if len(numbers) + (self.normal_resistivity is None) < 3 and self.names is None:
            raise ValueError(f"superconductor '{self.name}': values by expression or table need their ElementNames")

    def bind(self, positions, elements) -> None:
        """Its positions among the solver's window elements `elements` (the order its ElementNames were made in)."""
        self.positions = positions
        if self.names is not None and not np.array_equal(self.names.elements, elements[positions]):
            raise RuntimeError(f"superconductor '{self.name}': the values of its law belong to other elements")

    def law(self, mean_flux, time) -> tuple:
        """(J_c [A/m^2], n, rho_n [Ohm m] or None) per element (s,) at the element-mean B (s, d) and t: J_c <= 0 gives
        0 (normal state, needs rho_n). The shares of a winding scale J_c and the normal conductance."""
        count = mean_flux.shape[0]
        names = None if self.names is None else self.names.at(mean_flux, time)
        if isinstance(self.critical_current, CriticalCurrentTable):
            critical = self.critical_current(mean_flux, names)
        elif callable(self.critical_current):
            critical = self.critical_current(names, count)
        else:
            critical = np.full(count, self.critical_current)
        if self.elliptic is not None:
            critical = critical * self.elliptic.factor(mean_flux)
        elif self.kim_field > 0.0:
            critical = critical / (1.0 + _magnitude(mean_flux) / self.kim_field)
        index = self.power_index(names, count) if callable(self.power_index) else np.full(count, self.power_index)
        normal = self.normal_resistivity
        if normal is not None:
            normal = normal(names, count) if callable(normal) else np.full(count, normal)
            if normal.min(initial=1.0) <= 0.0:
                raise ValueError(f"superconductor '{self.name}': normal_resistivity gives {normal.min():.6g}: it must "
                                 'be > 0')
        lost = critical <= 0.0
        if lost.any():
            if normal is None:
                raise ValueError(f"superconductor '{self.name}': critical_current_density is {critical.min():.6g} "
                                 f'A/m^2 in {int(lost.sum())} elements at t = {time:.6g} s: without superconductivity '
                                 'the current needs a resistivity to flow in. Set normal_resistivity (the normal state '
                                 'of the superconductor, or its stabiliser spread over the cross-section)')
            critical, index = np.where(lost, 0.0, critical), np.where(lost, 1.0, index)
        if index.min(initial=1.0) < 1.0:
            raise ValueError(f"superconductor '{self.name}': power_index gives {index.min():.6g} at t = {time:.6g} s: "
                             'it must be >= 1 where critical_current_density > 0')
        if self.shares is not None:
            critical = critical * self.shares[1]
            normal = None if normal is None else normal / self.shares[0]
        return critical, index, normal

    def clear(self) -> None:
        self.loss = self.energy = 0.0
        self.times.clear()
        self.energies.clear()

    def record(self, time, loss, energy_step) -> None:
        self.loss = loss
        self.energy += energy_step
        self.times.append(time)
        self.energies.append(self.energy)

    def saved(self) -> tuple:
        return self.loss, self.energy, list(self.times), list(self.energies)

    def restore(self, state) -> None:
        self.loss, self.energy, times, energies = state
        self.times, self.energies = list(times), list(energies)

    def cycle_loss(self, period) -> float:
        """Energy dissipated over the last whole period [J per depth] (cycle_energy)."""
        return cycle_energy(self.times, self.energies, period)


def step_laws(regions, owner, mean_flux, time) -> tuple:
    """(J_c, n, rho_n: inf where a region has none, None when no region has one) per superconducting element: region
    number owner (s,), element-mean B (s, d)."""
    critical, index = np.empty(owner.size), np.empty(owner.size)
    normal = None if all(region.normal_resistivity is None for region in regions) else np.full(owner.size, np.inf)
    for number, region in enumerate(regions):
        rows = np.flatnonzero(owner == number)
        critical[rows], index[rows], own = region.law(mean_flux[rows], time)
        if own is not None:
            normal[rows] = own
    return critical, index, normal


class SuperconductorTerms:
    """The power-law terms of every superconducting FEM element of the 2D transient solver on its own degree-4 rule:
    built from the element geometry (weights x r axisymmetric, per depth)."""

    def __init__(self, regions, positions, local_dofs, weights, basis_values):
        self.regions = regions
        self.positions = positions                 # (s,) positions among the FEM elements
        self.local_dofs = local_dofs               # (s, 3)
        self.weights = weights                     # (s, q) per depth
        self.basis = basis_values                  # (q, 3)
        owner = np.empty(positions.size, dtype=np.int64)
        for number, region in enumerate(regions):
            owner[np.searchsorted(positions, region.positions)] = number
        self.owner = owner                         # region number per superconducting element
        self.power_index = None                    # (s,) n of the step (set_step)
        self.critical_field = np.array([region.critical_field for region in regions])[owner]
        self.critical_current = None               # (s,) J_c of the step (set_step)
        self.shunt = None                          # (s,) 1 / rho_n [S/m] of the step (set_step), None: no normal state
        self.rate_history = None                   # (s, 3) history / dt of the step's local dofs (set_step)
        self.scale = None
        self.piece = np.full(positions.size, -1)   # (s,) piece of net current 0 (isolate), -1: E = -dA/dt alone
        self.n_pieces = 0

    def isolate(self, piece, n_pieces) -> None:
        """Each piece 0 .. n_pieces - 1 of (s,) takes its own E = -dA/dt + v (planar; v: evaluate)."""
        self.piece, self.n_pieces = piece, n_pieces

    def set_step(self, scale, history_rate, last_mean_flux, time) -> None:
        """The step's c0 / dt, history / dt (n_dofs) and the law at the step-start element-mean B (w, 2) and t."""
        self.scale = float(scale)
        self.rate_history = history_rate[self.local_dofs]
        self.critical_current, self.power_index, normal = step_laws(self.regions, self.owner, last_mean_flux[
            self.positions], time)
        self.shunt = None if normal is None else 1.0 / normal

    def clear_step(self) -> None:
        self.scale = self.rate_history = self.critical_current = None

    def evaluate(self, values, drive=None):
        """(E (s, q), J (s, q), local force -int phi J dV (s, 3), dJ/dE (s, q)) at nodal A and the pieces' v [V/m]
        (n_pieces,) (None: 0) for the step context."""
        rate = (self.scale * values[self.local_dofs] - self.rate_history) @ self.basis.T     # (s, q) dA/dt
        strength = -rate
        if drive is not None and self.n_pieces:
            strength += np.append(drive, 0.0)[self.piece][:, None]
        current, slope = power_law_current(strength, self.critical_current[:, None], self.power_index[:, None],
                                           self.critical_field[:, None])
        if self.shunt is not None:
            current, slope = current + self.shunt[:, None] * strength, slope + self.shunt[:, None]
        local = -np.einsum('sq,sq,qi->si', self.weights, current, self.basis)
        return strength, current, local, slope

    def tangent_blocks(self, slope) -> np.ndarray:
        """(s, 3, 3) c0 / dt int dJ/dE phi_i phi_j dV."""
        return self.scale * np.einsum('sq,sq,qi,qj->sij', self.weights, slope, self.basis, self.basis)

    def piece_currents(self, current) -> np.ndarray:
        """Net power-law current int J dA per piece [A]."""
        totals = np.einsum('sq,sq->s', self.weights, current)
        return np.bincount(self.piece + 1, totals, minlength=self.n_pieces + 1)[1:]

    def settle(self, values, start, conductance, load) -> np.ndarray:
        """The pieces' v at which the net current int J(v - dA/dt) dA + conductance v - load of each is 0 at nodal A
        (load, conductance (n_pieces,): their metal): increasing in v, Newton from `start` inside a shrinking
        bracket."""
        rows = np.flatnonzero(self.piece >= 0)
        piece, weights = self.piece[rows], self.weights[rows]
        rate = (self.scale * values[self.local_dofs[rows]] - self.rate_history[rows]) @ self.basis.T
        critical, index, field = self.critical_current[rows], self.power_index[rows], self.critical_field[rows]
        shunt = None if self.shunt is None else self.shunt[rows, None]
        with np.errstate(divide='ignore', invalid='ignore'):
            metal = np.where(conductance > 0.0, load / conductance, np.nan)   # v of the metal alone
        low, high = np.full(self.n_pieces, np.inf), np.full(self.n_pieces, -np.inf)
        np.minimum.at(low, piece, rate.min(axis=1))    # every E <= 0 there, >= 0 at high
        np.maximum.at(high, piece, rate.max(axis=1))
        low, high = np.fmin(low, metal), np.fmax(high, metal)
        resolution = 4.0 * np.finfo(np.float64).eps * np.maximum(np.abs(low), np.abs(high))   # of E in the piece
        drive = np.clip(start, low, high)
        last = np.full(self.n_pieces, np.inf)
        for _ in range(_SETTLE_ITERATIONS):
            strength = drive[piece][:, None] - rate
            current, slope = power_law_current(strength, critical[:, None], index[:, None], field[:, None])
            if shunt is not None:
                current, slope = current + shunt * strength, slope + shunt
            current, slope = weights * current, weights * slope
            net = np.bincount(piece, current.sum(axis=1), minlength=self.n_pieces) + conductance * drive - load
            size = np.bincount(piece, np.abs(current).sum(axis=1), minlength=self.n_pieces)
            size += np.abs(conductance * drive) + np.abs(load)
            low, high = np.where(net <= 0.0, drive, low), np.where(net >= 0.0, drive, high)
            if ((np.abs(net) <= _SETTLE_TOLERANCE * size) | (high - low <= resolution)).all():
                break
            step = drive - net / (np.bincount(piece, slope.sum(axis=1), minlength=self.n_pieces) + conductance)
            newton = (step > low) & (step < high) & (np.abs(net) <= 0.5 * last)
            last = np.abs(net)
            drive = np.where(newton, step, 0.5 * (low + high))
        return drive

    def piece_tangent(self, slope, n_dofs) -> tuple:
        """(CSR (n_dofs, n_pieces) of int dJ/dE phi_i dA, (n_pieces,) int dJ/dE dA)."""
        from scipy.sparse import csr_matrix
        rows = np.flatnonzero(self.piece >= 0)
        weighted = self.weights[rows] * slope[rows]
        coupling = csr_matrix(((weighted @ self.basis).ravel(), (self.local_dofs[rows].ravel(),
                                                                 np.repeat(self.piece[rows], 3))),
                              shape=(n_dofs, self.n_pieces))
        return coupling, np.bincount(self.piece[rows], weighted.sum(axis=1), minlength=self.n_pieces)

    def element_values(self, strength, current):
        """(mean J (s,) [A/m^2], mean J . E (s,) [W/m^3], total int J . E dV per region (list) [W per depth])."""
        measure = self.weights.sum(axis=1)
        mean_current = np.einsum('sq,sq->s', self.weights, current) / measure
        power = np.einsum('sq,sq,sq->s', self.weights, current, strength)
        totals = [float(power[self.owner == number].sum()) for number in range(len(self.regions))]
        return mean_current, power / measure, totals
