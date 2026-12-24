"""Loads of an accelerated or steadily turning frame on the FEM solids (InertialLoads with AccelerationLoad and
CentrifugalLoad: the frame's acceleration times the consistent mass) and the Coriolis coupling of vibration modes in a
turning frame (GyroscopeCoupling: angular gain, rate sensitivity, mode frequencies at a given rate)."""
# The displacement u is relative to the frame, whose supports move with it. Newton's law in the frame:
#   rho (u'' + 2 W x u' + W' x (d + u) + W x (W x (d + u))) + rho a = div sigma + f,   d = X - X0 (axis point),
# a: acceleration of the frame's point X0, W: angular velocity. Terms here:
#   AccelerationLoad: -rho (a + W' x d), also harmonic or a function of time (W' u is of second order, left out);
#   CentrifugalLoad: -rho W x (W x d) of a steady W, static studies. The term in u, the spin softening, is not in the
#     stiffness; its size against the elastic energy is reported (softening_ratio).
#   GyroscopeCoupling: 2 rho W x u' between modes. gamma_sd = int rho phi_s . (e x phi_d) dV per rate axis e; the drive
#     mode's velocity loads the sense mode with -2 W gamma_sd q_d'. Angular gain kappa = gamma_sd / sqrt(m_s m_d), in
#     [-1, 1]: the vibration of two equal modes turns at -kappa W against the frame, their frequencies split by 2
#     kappa W. Frequencies at a finite rate: q'' + G q' + (diag(w^2) - P) q = 0 over the solved modes, G = 2 W . gamma,
#     P = int rho (W x phi_i) . (W x phi_j) dV (spin softening), both mass-normalised.
# Every load is -M times the nodal acceleration field, which is linear in X: P1 / P2 elements hold it exactly.
# Axisymmetric solids (x = r, y = z): a along the axis, W about it (a centrifugal load rho W^2 r).
import math

import numpy as np

from ...core.solver_base import ResultNotSolved
from .modal_superposition import AXES, ModalBasis, SolidLayout, cross

SOFTENING_LIMIT = 0.01      # softening ratio above which the centrifugal result warns
_UNSTABLE = 1e-6            # real part of a mode's eigenvalue relative to the largest frequency
_MASS_PURPOSE = 'a load of an accelerated or turning frame'


class AccelerationLoad:
    """One acceleration_load feature: frame acceleration (d,) [m/s^2] at `centre` (d,) [m] and angular acceleration
    (3,) [rad/s^2] about it."""
    kind = 'acceleration_load'

    def __init__(self, name, acceleration, angular, centre):
        self.name = name
        self.acceleration = np.asarray(acceleration, dtype=np.float64)
        self.angular = np.asarray(angular, dtype=np.float64)
        self.centre = np.asarray(centre, dtype=np.float64)

    def change(self, linear, angular) -> None:
        self.acceleration = self.acceleration + np.asarray(linear, dtype=np.float64)
        self.angular = self.angular + np.asarray(angular, dtype=np.float64)

    def frame_acceleration(self, points) -> np.ndarray:
        """(n, d) acceleration of the frame at points (n, d) [m]."""
        field = np.tile(self.acceleration, (len(points), 1))
        return field + cross(self.angular, points - self.centre) if self.angular.any() else field


class CentrifugalLoad:
    """One centrifugal_load feature: steady angular velocity (3,) [rad/s] about the axis through `centre` (d,) [m]."""
    kind = 'centrifugal_load'

    def __init__(self, name, velocity, centre):
        self.name = name
        self.velocity = np.asarray(velocity, dtype=np.float64)
        self.centre = np.asarray(centre, dtype=np.float64)

    def change(self, velocity) -> None:
        self.velocity = self.velocity + np.asarray(velocity, dtype=np.float64)

    def frame_acceleration(self, points) -> np.ndarray:
        """(n, d) centripetal acceleration of the frame at points (n, d) [m]."""
        if points.shape[1] == 3:
            return cross(self.velocity, cross(self.velocity, points - self.centre))
        distance = points - self.centre
        if self.velocity[2] == 0.0:   # axisymmetric: about y, the radius is x itself
            return np.stack([-self.velocity[1] ** 2 * distance[:, 0], np.zeros(len(points))], axis=1)
        return -self.velocity[2] ** 2 * distance


class InertialLoads:
    """The frame loads of one FEM solid, at most one of each kind (solver attribute inertial_loads); keeps the
    consistent mass of the last assembly."""

    def __init__(self, physics):
        self.physics = physics
        self.loads = {}   # kind -> load
        self._mass, self._key, self._layout = None, None, None

    def add(self, load) -> None:
        if load.kind in self.loads:
            raise ValueError(f"{self.physics._label()}: {load.kind} '{load.name}': the solid already has "
                             f"'{self.loads[load.kind].name}' (one per solid)")
        self.loads[load.kind] = load
        self.changed()

    def changed(self) -> None:
        """A load value changed: the next solve reads it, a kept static state of the modes is stale."""
        physics = self.physics
        physics._loads_dirty = True
        if physics.prestressed:
            if hasattr(physics, '_drop_prestress'):   # tetrahedra: the kept factor of the static state too
                physics._drop_prestress()
            else:
                physics._prestress = None

    def forget_mass(self) -> None:
        """The density changed."""
        self._mass = None
        self.changed()

    def _current_mass(self):
        """(host CSR consistent mass, SolidLayout) of the current assembly."""
        physics = self.physics
        key = (physics.system.full if physics.domain.mesh.points.shape[1] == 3 else physics.system.dofs,
               physics._solid)
        if self._mass is None or any(new is not old for new, old in zip(key, self._key)):
            self._mass = physics.system.mass(physics._solid_density(_MASS_PURPOSE))
            self._layout, self._key = SolidLayout(physics), key
        return self._mass, self._layout

    def _force(self, loads) -> np.ndarray:
        mass, layout = self._current_mass()
        field = sum(load.frame_acceleration(layout.points) for load in loads)
        return -(mass @ field.reshape(-1))

    def vector(self) -> np.ndarray:
        """(n d,) nodal force of every load (planar: per metre of depth)."""
        return self._force(self.loads.values())

    def nodal_acceleration(self) -> np.ndarray:
        """(n d,) frame acceleration a at the dof points with vector() = -M a."""
        _, layout = self._current_mass()
        return sum(load.frame_acceleration(layout.points) for load in self.loads.values()).reshape(-1)

    # ---- results ----
    def result(self, load) -> dict:
        """'table' of a load: after a frequency response the transmissibility at the frequency probes, else its total
        force (and the softening ratio of a centrifugal load)."""
        physics = self.physics
        if physics._shows_harmonic and load.kind == AccelerationLoad.kind:
            return self._transmissibility(load)
        mass, layout = self._current_mass()
        dimensions = layout.dimensions
        depth, per_depth = physics._duffing_depth()
        force = depth * self._force([load]).reshape(-1, dimensions).sum(axis=0)
        along = np.tile(np.eye(dimensions)[-1], len(layout.points))
        total = depth * float(along @ (mass @ along))
        names = [f'F_{axis}' for axis in AXES[:dimensions]]
        unit = 'N/m' if per_depth else 'N'
        columns, units = ['feature', 'mass', *names], ['', 'kg/m' if per_depth else 'kg', *(unit for _ in names)]
        row = [load.name, total, *(float(value) for value in force)]
        extras = {'mass': total, **dict(zip(names, row[2:]))}
        if load.kind == CentrifugalLoad.kind:
            ratio = self._softening_ratio(load, mass, dimensions)
            columns.append('softening_ratio')
            units.append('1')
            row.append(ratio)
            extras['softening_ratio'] = ratio
            extras['warnings'] = [] if not ratio > SOFTENING_LIMIT else [
                f'the solid turns fast for its stiffness: the growth of the centrifugal force with the displacement, '
                f'which is left out, is about {100.0 * ratio:.3g} % of the elastic restoring force; displacements are '
                'too small by about that share']
        return {'kind': 'table', 'columns': columns, 'units': units, 'rows': [row], **extras}

    def _softening_ratio(self, load, mass, dimensions) -> float:
        """int rho |W x u|^2 dV / (u . K u) of the shown static state (NaN without one)."""
        system = self.physics.system
        if system.load is None or self.physics._shows_mode or self.physics._shows_harmonic:
            return math.nan
        displacement = np.asarray(system.unknown, dtype=np.float64).reshape(-1, dimensions)
        if load.velocity[1] != 0.0 and dimensions == 2:   # about the axis of an axisymmetric solid
            turned = load.velocity[1] * displacement * np.array([1.0, 0.0])
        else:
            turned = cross(load.velocity, displacement)
        flat = displacement.reshape(-1)
        elastic = float(flat @ (system.operator @ flat))
        return float(turned.reshape(-1) @ (mass @ turned.reshape(-1))) / elastic if elastic > 0.0 else 0.0

    def _transmissibility(self, load) -> dict:
        """'table' [probe, frequency, transmissibility, phase] of the absolute acceleration a - w^2 u at every
        frequency probe over the frame's acceleration there."""
        physics = self.physics
        if not physics.frequency_probes:
            raise ResultNotSolved(f"acceleration load '{load.name}': add a frequency_probe at each point whose "
                                  'transmissibility you want')
        rows = []
        for probe, point in zip(physics.frequency_probes, self._probe_points()):
            frequencies, values = probe[0].recorded()
            frame = load.frame_acceleration(point[None, :])[0]
            size = float(np.linalg.norm(frame))
            displacement = np.stack([values[component] for component in probe[0].components], axis=1)
            total = frame - (2.0 * math.pi * frequencies[:, None]) ** 2 * displacement
            with np.errstate(divide='ignore', invalid='ignore'):   # the point of rest of a purely angular motion
                ratio = np.sqrt(np.sum(np.abs(total) ** 2, axis=1)) / size
            phase = np.angle(total @ frame)
            rows += [[probe[0].label, *map(float, row)] for row in zip(frequencies, ratio, phase)]
        return {'kind': 'table', 'columns': ['probe', 'frequency', 'transmissibility', 'phase'],
                'units': ['', 'Hz', '1', 'rad'], 'rows': rows}

    def _probe_points(self) -> list:
        """(d,) coordinates [m] of each frequency probe."""
        physics = self.physics
        if physics.domain.mesh.points.shape[1] == 2:
            return [np.asarray(physics.domain.mesh.points[node], dtype=np.float64)
                    for _, node in physics.frequency_probes]
        points = physics.system.full.dof_points()
        return [weights @ points[dofs] for dofs, weights in physics._record_layout()[0]]


# ---- Coriolis coupling of modes ----
def rate_response(gamma, sense_mass, drive_omega, sense_omega, quality):
    """Complex sense amplitude per drive amplitude and per rad/s: -2 (gamma / m_s) j w_d / (w_s^2 - w_d^2 + j w_d w_s /
    Q)."""
    stiffness = sense_omega ** 2 - drive_omega ** 2 + 1j * drive_omega * sense_omega / quality
    return -2.0 * gamma / sense_mass * 1j * drive_omega / stiffness


def rotating_frequencies(omega, gyroscopic, softening) -> tuple:
    """(frequencies (m,) [Hz] ascending, unstable) of q'' + G q' + (diag(omega^2) - P) q = 0 with G (m, m)
    antisymmetric and P (m, m), both mass-normalised; the frequency of a mode that drifts away (a rate beyond the
    first critical speed) is NaN and unstable True."""
    omega = np.asarray(omega, dtype=np.float64)
    m, scale = omega.size, float(omega.max())
    matrix = np.zeros((2 * m, 2 * m))   # time in units of 1 / scale
    matrix[:m, m:] = np.eye(m)
    matrix[m:, :m] = np.asarray(softening) / scale ** 2 - np.diag((omega / scale) ** 2)
    matrix[m:, m:] = -np.asarray(gyroscopic) / scale
    values = np.linalg.eigvals(matrix)
    moving = np.sort(values.imag[(values.imag > _UNSTABLE) & (np.abs(values.real) <= _UNSTABLE)])
    found = np.full(m, math.nan)
    found[m - moving.size:] = moving * scale / (2.0 * math.pi)
    return found, moving.size < m


class GyroscopeCoupling:
    """One gyroscope_coupling feature: 1-based drive and sense mode numbers of the last eigenfrequency solve, the
    quality factor of the sense mode, the rate vector (3,) [rad/s] the frequencies are reported at."""

    def __init__(self, name, drive_mode, sense_mode, quality_factor, rate):
        self.name, self.drive_mode, self.sense_mode = name, int(drive_mode), int(sense_mode)
        self.quality_factor = float(quality_factor)
        self.rate = np.asarray(rate, dtype=np.float64)

    def result(self, physics) -> dict:
        """'table' with one row per rate axis; extras rotating_frequencies [Hz], frequencies [Hz], warnings."""
        label = f"gyroscope coupling '{self.name}'"
        basis = ModalBasis(physics, label)
        found = len(basis.modes)
        if max(self.drive_mode, self.sense_mode) > found:
            raise ResultNotSolved(f'{label}: mode {max(self.drive_mode, self.sense_mode)} was not solved (the '
                                  f'eigenfrequency study found {found}); raise n_resonances')
        drive, sense = self.drive_mode - 1, self.sense_mode - 1
        axes, gamma = basis.coriolis((sense, drive))
        mass_d, mass_s = basis.masses[drive], basis.masses[sense]
        rows = []
        for axis, value in zip(axes, gamma[:, 0, 1]):
            response = rate_response(value, mass_s, basis.omega[drive], basis.omega[sense], self.quality_factor)
            rows.append([axis, float(value / math.sqrt(mass_d * mass_s)), float(value), abs(response),
                         math.atan2(response.imag, response.real) if response else 0.0,
                         float(basis.frequencies[drive]), float(basis.frequencies[sense])])
        extras, warnings = {'frequencies': [float(value) for value in basis.frequencies]}, []
        if self.rate.any():
            frequencies, unstable = self._rotating(basis)
            extras['rotating_frequencies'] = [float(value) for value in frequencies]
            if unstable:
                warnings.append('at this rate a mode no longer vibrates (beyond a critical speed of the solved modes)')
        best = max(rows, key=lambda row: abs(row[1]))
        return {'kind': 'table', 'columns': ['axis', 'angular_gain', 'coriolis_mass', 'sensitivity',
                                             'sensitivity_phase', 'drive_frequency', 'sense_frequency'],
                'units': ['', '1', basis.mass_unit, 's', 'rad', 'Hz', 'Hz'], 'rows': rows, 'best_axis': best[0],
                'angular_gain': best[1], 'sensitivity': best[3], **extras, 'warnings': warnings}

    def _rotating(self, basis) -> tuple:
        axes, gamma = basis.coriolis()
        root = np.sqrt(np.outer(basis.masses, basis.masses))
        rate = [self.rate[AXES.index(axis)] for axis in axes]
        gyroscopic = 2.0 * np.tensordot(rate, gamma, axes=1) / root
        return rotating_frequencies(basis.omega, gyroscopic, basis.turned_mass(self.rate) / root)
