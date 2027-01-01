"""EM MaterialGrid arrays per polarisation (register_em_arrays), the DrudePole / LorentzPole dispersion poles (AxisPole:
one acting on a single permittivity entry) and the TFSF box outline warnings."""
import math
from collections.abc import Mapping

import numpy as np
from ...core.backend import host_copy, write_host_into

from ...core.constants import DTYPE, EPS0
from ...core.model_check import STRICT


# Gyration vector of a magneto-optic material (eps_ij += j e_ijk g_k, model axes; model.schema GYRATION_PROPERTY_NAMES):
# polarisation -> the optional MaterialGrid arrays its solver reads (allocated only when a material sets them). hz: g_z
# (eps_xy = eps_xy + j g_z, eps_yx = eps_xy - j g_z) in the operator; modes: g_x / g_y (eps_yz = j g_x, eps_zx = j g_y)
# in the first-order non-reciprocal phase shift of every mode only.
GYRATION_ARRAYS = {'hz': ('gyration_z',), 'modes': ('gyration_x', 'gyration_y')}
GYRATION_Z = 'gyration_z'

# polarisation -> MaterialGrid arrays (default value) an EM solver reads; hz never reads eps_r; 'modes' (em_modes, the
# cross-section solver) reads all three (eps_r = eps_zz).
EM_MATERIAL_SCHEMAS = {
    'ez': {'eps_r': 1.0, 'mu_r': 1.0, 'sigma_e': 0.0, 'sigma_m': 0.0},
    'hz': {'eps_xx': 1.0, 'eps_yy': 1.0, 'mu_r': 1.0, 'sigma_e': 0.0, 'sigma_m': 0.0},
    'modes': {'eps_r': 1.0, 'eps_xx': 1.0, 'eps_yy': 1.0, 'mu_r': 1.0, 'sigma_e': 0.0, 'sigma_m': 0.0},
}


# loss tangent -Im / Re of an outer (incidence, exterior, surrounding) medium: up to the first (transparent glasses and
# crystals of the library) a formula for a lossless medium takes the real part silently, amplitudes are off by about the
# tangent; up to the second with a warning, above it refuses (core.model_check)
LOSSLESS_TANGENT = 1e-6
SMALL_LOSS_TANGENT = 1e-3
_GAIN_ROUND_OFF = 1e-9   # of the opposite sign: gain beyond round-off is refused
# loss of one time step, sigma_e dt / (eps0 eps_r), below which the single-precision E update has none: its factor
# (1 - x) / (1 + x), x half of it, rounds to 1
DROPPED_STEP_LOSS = 2.0 ** -25
DIVERGENCE_CHECK_STEPS = 500   # FDTD steps between two stop_if_diverged calls past an overridden time-step check


def stop_if_diverged(value, label, n_step) -> None:
    """RuntimeError when `value` (a sum or energy of the fields, one host sync) is not finite."""
    if not math.isfinite(float(value)):
        raise RuntimeError(f"{label}: the fields became non-finite by step {n_step}: the time step is unstable for "
                           "these materials (model_check 'warning' let the run start); lower courant_factor or raise "
                           'the permittivity')


def loss_is_stepped(sigma_e, permittivity, dt):
    """Whether a conductivity sigma_e [S/m] acts in the single-precision FDTD update of a cell at the time step dt [s]
    (DROPPED_STEP_LOSS). A smaller one counts as no loss for the parts of the engine that know lossless cells only; the
    absorbed power still takes it. Of either sign; scalars or arrays."""
    return abs(sigma_e) * float(dt) > DROPPED_STEP_LOSS * EPS0 * abs(permittivity)


def outer_medium_value(name, value, what, effect='', model_check=STRICT) -> float:
    """Real part of eps or mu (`name`) of the outer medium of a formula for a lossless one. Loss above LOSSLESS_TANGENT
    is reported once per `what` and `name` with `effect` (what it does to the result): model_check.warn up to
    SMALL_LOSS_TANGENT, above it model_check.refuse. ValueError for gain or a real part <= 0."""
    value = complex(value)
    loss = -value.imag / value.real if value.real > 0.0 else math.nan
    if not loss >= -_GAIN_ROUND_OFF:
        raise ValueError(f'{what} must be lossless with positive {name}, got {name} = {value:.6g}')
    if loss > SMALL_LOSS_TANGENT:
        model_check.refuse(f'{what} must be lossless (a loss tangent up to {SMALL_LOSS_TANGENT:g} runs with a '
                           f'warning), got {name} = {value:.6g}, loss tangent {loss:.3g}',
                     f'the formula for a lossless medium takes the real part; {effect}. At this loss the result can be '
                     'far off', key=('outer medium', what, name))
    elif loss > LOSSLESS_TANGENT:
        model_check.warn(f'{what} absorbs slightly ({name} = {value:.6g}, loss tangent {loss:.3g}); the formula for a '
                   'lossless medium takes the real part', effect, key=('outer medium', what, name))
    return value.real


class LazyState(Mapping):
    """A state() dict whose entries named in `readers` are made on access (`readers[name]()` per read: e.g. a device
    copy of a parked MaterialGrid array), the others as stored; keys and order those of `state`."""

    def __init__(self, state, readers):
        self._state = state
        self._readers = readers

    def __getitem__(self, name):
        value = self._state[name]   # KeyError for an unknown key
        reader = self._readers.get(name)
        return value if reader is None else reader()

    def __contains__(self, name):
        return name in self._state

    def __iter__(self):
        return iter(self._state)

    def __len__(self):
        return len(self._state)


def material_state(state, materials) -> Mapping:
    """`state` itself, or a LazyState reading its parked MaterialGrid entries (MaterialGrid.park) through
    device_array (a full-grid device copy per read)."""
    parked = [name for name in state if name in materials.parked]
    if not parked:
        return state
    return LazyState(state, {name: (lambda name=name: materials.device_array(name)) for name in parked})


def register_em_arrays(materials, polarization):
    """Register EM_MATERIAL_SCHEMAS[polarization] on a MaterialGrid (existing arrays kept); new hz / modes eps_xx /
    eps_yy start from eps_r when an E_z physics or script registered it."""
    registered = materials.property_names()
    if polarization in ('hz', 'modes') and 'eps_r' in registered:
        for name in ('eps_xx', 'eps_yy'):
            if name not in registered:   # assign: eps_r may be parked on the host (MaterialGrid.park)
                materials.add_property(name, 1.0)
                materials.assign(name, None, materials.eps_r)
    materials.add_properties(EM_MATERIAL_SCHEMAS[polarization])


def material_solution_state(solver, names) -> dict:
    """Snapshot solutions (materials=True): host copies of the MaterialGrid arrays `names` and of the crystallinity of
    the solver's phase_change_media (both written by couplings)."""
    materials = solver.domain.materials
    return {'arrays': {name: host_copy(getattr(materials, name)) for name in names},
            'crystallinity': [host_copy(medium.crystallinity) for medium in getattr(solver, 'phase_change_media', ())]}


def restore_material_solution(solver, state) -> None:
    """Write a material_solution_state back in place, without materials_changed (a snapshot read only renders and the
    live state is written back the same way afterwards)."""
    materials = solver.domain.materials
    for name, values in state['arrays'].items():
        write_host_into(getattr(materials, name), values)
    media = getattr(solver, 'phase_change_media', ())
    if len(media) != len(state['crystallinity']):
        raise RuntimeError(f"{type(solver).__name__} restore_solution: {len(state['crystallinity'])} phase-change media "
                           f'in the state, {len(media)} in the solver (a state of another build?)')
    for medium, values in zip(media, state['crystallinity']):
        write_host_into(medium.crystallinity, values)


def tfsf_outline_warnings(physics, boxes, uniform=False):
    """Warning per TFSF box (x0, x1, y0, y1 total-field cells) with an outline cell (the two cells across each box edge;
    no y edges with full_period_y, none along an open_faces side) that is not vacuum (FDTD) or, uniform=True (FDFD),
    differs from outline cell (x0 - 1, y0): EM_MATERIAL_SCHEMAS values (as the model's _is_vacuum), a pole or PEC (one
    host sync per box)."""
    if not boxes:
        return []
    materials = physics.domain.materials
    grid = physics.domain.grid
    xp = physics.domain.xp
    pole_cells = []
    for pole, box, cropped_mask in physics.dispersive_regions:
        covered = xp.ones((grid.nx, grid.ny), dtype=xp.bool_)
        if box is not None:
            covered[...] = False
            covered[box] = cropped_mask
        pole_cells.append(covered)
    x_centers, y_centers = physics.domain.cell_centers()
    warnings = []
    for source in boxes:
        x0, x1, y0, y1 = source.x0, source.x1, source.y0, source.y1
        full_period_y = getattr(source, 'full_period_y', False)
        row_start = 0 if full_period_y else y0 - 1
        region = (slice(x0 - 1, x1 + 1), slice(row_start, grid.ny if full_period_y else y1 + 1))
        reference = (0, y0 - row_start)   # outline cell (x0 - 1, y0) in the region
        outline = xp.zeros((x1 - x0 + 2, region[1].stop - row_start), dtype=xp.bool_)
        for name, vacuum_value in EM_MATERIAL_SCHEMAS[physics.polarization].items():
            values = materials.device_array(name, region)   # a parked (host) array: the region moves
            if uniform:
                target = values[reference]
                tolerance = DTYPE(1e-6) * xp.abs(target) + DTYPE(1e-12)
            else:
                target, tolerance = DTYPE(vacuum_value), DTYPE(1e-6 * vacuum_value + 1e-12)
            outline |= xp.abs(values - target) > tolerance
        for covered in pole_cells:
            covered = covered[region]
            outline |= (covered != covered[reference]) if uniform else covered
        if physics.pec_cells is not None:
            outline |= physics.pec_cells[region]
        if full_period_y:
            outline[2:-2, :] = False
        else:
            outline[2:-2, 2:-2] = False
        open_faces = getattr(source, 'open_faces', ())   # a y side opening onto a mirror plane is no edge
        if 'y_lo' in open_faces:
            outline[2:-2, :2] = False
        if 'y_hi' in open_faces:
            outline[2:-2, -2:] = False
        n_mismatched = int(outline.sum())
        if not n_mismatched:
            continue
        i, j = np.unravel_index(int(xp.argmax(outline)), outline.shape)
        where = f"({x_centers[x0 - 1 + i]:.4g}, {y_centers[row_start + j]:.4g}) m"
        if uniform:
            warnings.append(f"TFSF box cells [{x0}, {x1}) x [{y0}, {y1}): {n_mismatched} cells along its edges differ "
                            f"from the background cell at ({x_centers[x0 - 1]:.4g}, {y_centers[y0]:.4g}) m "
                            f"(permittivity, mu_r, a conductivity, a dispersive pole or PEC), the first at {where}: "
                            f"the incident wave is computed for that background, so incident light leaks into the "
                            f"scattered field; keep the box edges in one uniform medium")
        else:
            warnings.append(f"TFSF box cells [{x0}, {x1}) x [{y0}, {y1}): {n_mismatched} cells along its edges are "
                            f"not vacuum (permittivity, mu_r, a conductivity, a dispersive pole or PEC), the first at "
                            f"{where}: the incident field is computed for vacuum, so incident light leaks into the "
                            f"scattered field; keep the box edges in vacuum")
    return warnings


def _check_pole_values(pole_name, **values):
    """ValueError unless every value is finite and >= 0 (a negative damping or oscillator strength is gain: unstable
    in FDTD, Im chi > 0 in the harmonic solvers; gain media are their own feature)."""
    for name, value in values.items():
        if not (math.isfinite(float(value)) and float(value) >= 0.0):
            raise ValueError(f'{pole_name} {name} must be finite and >= 0, got {value!r}')


def _python_complex_for_scalar(chi):
    """A Python complex for a 0-d result, else the complex128 numpy array."""
    return complex(chi) if np.ndim(chi) == 0 else chi


class DrudePole:

    def __init__(self, omega_p: float, gamma: float, eps_inf: float = 1.0):
        _check_pole_values('DrudePole', omega_p=omega_p, gamma=gamma)
        if not math.isfinite(float(eps_inf)):
            raise ValueError(f'DrudePole eps_inf must be finite, got {eps_inf!r}')
        self.omega_p = DTYPE(omega_p)
        self.gamma = DTYPE(gamma)
        self.eps_inf = DTYPE(eps_inf)

    def ade_coefficients(self, dt: float):
        """(damping, drive) of the velocity-form step J += damping J + drive E^n: damping = c1 - 1 of the leap-frog J =
        c1 J + c2 E as its own factor (a float32 c1 ~ 1 keeps gamma dt only to ~6e-8 absolute)."""
        dt = float(dt)
        gamma = float(self.gamma)
        wp = float(self.omega_p)
        denom = 1.0 + gamma * dt / 2.0
        damping = DTYPE(-gamma * dt / denom)
        drive = DTYPE((EPS0 * wp ** 2 * dt) / denom)
        return damping, drive

    def susceptibility(self, omega):
        """Continuous-time chi of dJ/dt + gamma J = eps0 wp^2 E in exp(+j omega t): -wp^2/(omega^2 - j gamma omega)
        (Im < 0); the leap-frog FDTD update of both polarisations differs at O((omega dt)^2). omega [rad/s]: float or
        numpy array."""
        omega = np.asarray(omega, dtype=np.float64)
        omega_p = float(self.omega_p)
        gamma = float(self.gamma)
        return _python_complex_for_scalar(-omega_p ** 2 / (omega ** 2 - 1j * gamma * omega))


class LorentzPole:

    def __init__(self, delta_eps: float, omega_0: float, gamma: float):
        _check_pole_values('LorentzPole', delta_eps=delta_eps, omega_0=omega_0, gamma=gamma)
        self.delta_eps = DTYPE(delta_eps)
        self.omega_0 = DTYPE(omega_0)
        self.gamma = DTYPE(gamma)

    def ade_coefficients(self, dt: float):
        """(damping, restoring, drive) of the velocity-form step dP += damping dP - restoring P^n + drive E^n, P += dP
        (the centred P'' + gamma P' + w0^2 P = eps0 delta_eps w0^2 E; a1 ~ 2 / a2 ~ -1 in float32 lose w0^2 dt^2)."""
        dt = float(dt)
        w0 = float(self.omega_0)
        g = float(self.gamma)
        de = float(self.delta_eps)
        denom = 1.0 + g * dt / 2.0
        damping = DTYPE(-g * dt / denom)
        restoring = DTYPE(w0 ** 2 * dt ** 2 / denom)
        drive = DTYPE(EPS0 * de * w0 ** 2 * dt ** 2 / denom)
        return damping, restoring, drive

    def susceptibility(self, omega):
        """Continuous-time chi of P'' + gamma P' + w0^2 P = eps0 delta_eps w0^2 E in exp(+j omega t): delta_eps w0^2 /
        (w0^2 - omega^2 + j gamma omega) (Im < 0); the centred FDTD update differs at O((omega dt)^2). omega [rad/s]."""
        omega = np.asarray(omega, dtype=np.float64)
        omega_0 = float(self.omega_0)
        gamma = float(self.gamma)
        delta_eps = float(self.delta_eps)
        return _python_complex_for_scalar(delta_eps * omega_0 ** 2 / (omega_0 ** 2 - omega ** 2 + 1j * gamma * omega))


# model axis -> the axis of E whose permittivity entry a MaterialGrid array holds: eps_r is eps_zz wherever a type has
# components (the E_z types have no other; axisymmetric types: the azimuthal entry) and the whole eps of an
# isotropic one
PERMITTIVITY_ARRAY_AXES = {'eps_xx': 'x', 'eps_yy': 'y', 'eps_r': 'z'}
POLE_AXES = ('x', 'y', 'z')


class AxisPole:
    """A Drude / Lorentz `pole` that acts on E along one model `axis` only ('x' | 'y' | 'z': the entry eps_xx, eps_yy or
    eps_zz). Without susceptibility, gamma or step coefficients on purpose: a solver takes the poles of a component from
    poles_along, and code that forgets the axis fails instead of adding the pole to every component."""
    __slots__ = ('pole', 'axis')

    def __init__(self, pole, axis):
        if axis not in POLE_AXES:
            raise ValueError(f"the axis of a pole must be one of {', '.join(POLE_AXES)}, got {axis!r}")
        self.pole = check_pole(pole, axes=False)
        self.axis = axis


def check_pole(pole, axes=True):
    """`pole` itself; TypeError unless it is a DrudePole, a LorentzPole or (axes) an AxisPole."""
    if isinstance(pole, (DrudePole, LorentzPole)) or (axes and isinstance(pole, AxisPole)):
        return pole
    if isinstance(pole, AxisPole):
        raise TypeError(f"a pole of axis '{pole.axis}' needs a solver with the permittivity of each axis; this one is "
                        'isotropic')
    raise TypeError(f"a dispersive pole is a DrudePole or LorentzPole{' (or an AxisPole of one)' if axes else ''}, got "
                    f'{type(pole).__name__}')


def poles_along(entries, axis):
    """The entries (pole, ...) whose pole acts on E along `axis`, in order, an AxisPole replaced by its plain pole;
    `entries` itself when none is an AxisPole."""
    if not any(isinstance(entry[0], AxisPole) for entry in entries):
        return entries
    return [(entry[0].pole, *entry[1:]) if isinstance(entry[0], AxisPole) else entry for entry in entries
            if not isinstance(entry[0], AxisPole) or entry[0].axis == axis]


def pole_of_arrays(pole, permittivity_arrays):
    """`pole` as a solver with these permittivity arrays takes it: an AxisPole of an entry it does not have is None (as
    that eps component, no field of the solver sees it), of its only entry the plain pole; any other pole unchanged."""
    if not isinstance(pole, AxisPole):
        return pole
    axes = {PERMITTIVITY_ARRAY_AXES[array] for array in permittivity_arrays}
    if pole.axis not in axes:
        return None
    return pole.pole if len(axes) == 1 else pole


def _pole_step_term(pole, dt) -> float:
    """Pole term of the leap-frog bound (z = -1 mode, independent of gamma and sigma_e): Drude (omega_p dt)^2 / 4,
    Lorentz delta_eps (omega_0 dt)^2 / (4 - (omega_0 dt)^2); ValueError when omega_0 dt >= 2. Shared by the 2D, BOR and
    3D FDTD engines."""
    if isinstance(pole, DrudePole):
        return (float(pole.omega_p) * dt) ** 2 / 4.0
    resonance_step_squared = (float(pole.omega_0) * dt) ** 2
    if resonance_step_squared >= 4.0:
        raise ValueError(f'{_pole_label(pole)}: omega_0 dt = {math.sqrt(resonance_step_squared):.4g} >= 2, so the '
                         f'Lorentz update is unstable; lower courant_factor or refine the mesh')
    return float(pole.delta_eps) * resonance_step_squared / (4.0 - resonance_step_squared)


def _pole_label(pole) -> str:
    if isinstance(pole, AxisPole):
        return f'{_pole_label(pole.pole)} along {pole.axis}'
    if isinstance(pole, DrudePole):
        return f'Drude pole omega_p = {float(pole.omega_p):.4g} rad/s'
    return f'Lorentz pole delta_eps = {float(pole.delta_eps):.4g}, omega_0 = {float(pole.omega_0):.4g} rad/s'
