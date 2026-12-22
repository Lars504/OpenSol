"""magnetic_fields_h_ac (MagneticHACFEMPhysics): the time-harmonic 2D H formulation on a triangle mesh, planar or
axisymmetric (r, z), for linear conductors: net-current constraints, uniform applied fields, model mirror planes,
periodic / sector conditions and infinite elements of magnetic_fields_h_transient at one frequency.

Phasors: exp(+j omega t), peak amplitudes, as magnetic_fields_ac: X(t) = Re(X e^{j omega t}); an impedance of positive
reactance is inductive. The discretisation is the transient solver's own (h_formulation, whose module header holds the
symbols: Whitney circulations h_e, J_K = sum_k c_k h_k, element weights w_K, the air_resistivity floor), so this class
takes its geometry, features and build and replaces the time stepping: d/dt -> j omega in its step equation. Free edges:

    r(h) = j omega M h + sum_K w_K rho_K J_K c_K + j omega (L - M_layer g) - j omega G = -C lambda,   C^T h = I,

h_held = the applied field + sum_c I_c p_c (the conductors' line-field profiles). M: the Whitney mass at mu0 mu_dc
(real, diagonal), rho_K = 1 / sigma_dc or air_resistivity; L, M_layer, g: interface load, mass and lift of an applied
field beside an infinite-element layer, which reads J - J(g) (h_common / _bind_infinite_external); G: the load of an
applied field along a periodic cut (_bind_cut_drive). The operator K_rho + j omega M is complex symmetric (one LDL^T
through the 'linear' role, circuit.RecycledFactor: after a change of frequency or material GMRES on the kept factor);
conductors by the Schur complement of _responses (plain transposes). Each solve is repeated on its residual: the
correction loop, the solver contract, the solution state and the refusals are h_harmonic_common.HarmonicHFormulation's,
shared with the 3D type (h_harmonic3d).

Applied field (B_x e^{j phase_x}, B_y e^{j phase_y}): a component phase of its own gives an elliptical (rotating) field.
Its held profile, lift and loads are linear in the field, so the transient's binds run once per part of constant
direction (HarmonicExternalField.parts) and add up times the part's phase factor; their checks then hold for each part.

Time averages: q_loss = rho |J|^2 / 2 (loss_power its integral), w_mag = (mu H . H*) / 4 (magnetic_energy; beside a
lift of the reduced field h - g in the layer). Voltage V_c = depth (-lambda_c + p_c . R_held) (R_held the held rows'
residual), impedance V_c / I_c = R + j omega L. Input S = (1/2) [-lambda . I* + h_held* . R_held + j omega G . h*
- j omega L . h* - j omega (M_layer g)* . (h - g) - sum_K w_K rho_K J_K(g)* J_K]: Re S = loss_power, Im S = 2 omega
magnetic_energy; what is missing over |S| is power_balance_error.

External circuit (solver.circuit = core.circuit.FieldCircuit; conductors of drive 'circuit' are its X elements, linear
netlists only): the field is affine in the conductor currents, so the harmonic circuit is closed exactly through the
transient's port layout (h_formulation, circuit_ports). circuit_solve is the bordered system without loads,

    K h + C mu + B nu = a,   C^T h = b,   h_held = d        (B: the held edges, nu their reaction)

solved on the kept factor with the corrections above; port c: [0; e_c; p_c] / joined, V_c = depth (-mu_c - p_c . nu).
One solve per port and operator gives the impedance matrix Z (symmetric), one with the loads and the prescribed currents
the open-circuit voltages V0; the network solves V = Z I + V0 with its own elements, I from n+ into the conductor =
along +z, that of the joined conductor. The field is then corrected at these currents as a current-driven one, so its
residual, voltages and powers are those of a run with the same prescribed currents; a conductor voltage that misses the
circuit's by more than PORT_LIMIT raises.

Linear materials only: a saturation curve, Jiles-Atherton hysteresis, a remanence and an E-J power-law superconductor
have no phasor. add_bh_curve and add_superconductor raise; arrays of such a law that another physics put on the mesh are
refused at the build (core.model_check; overridden: linear at mu_dc)."""
import cmath
import math
from dataclasses import dataclass

import numpy as np

from ...core.circuit_mna import ABSTOL as CIRCUIT_CURRENT_ATOL
from ...core.mirror import touch_factor
from ...fem.assembly import blocks_csr, scatter_local
from ...fem.renderer import FEMFieldRenderer
from .h_formulation import (CONDUCTOR_DRIVES, DEFAULT_AIR_RESISTIVITY, MagneticHTransientFEMPhysics,
                            TransportConductor)
from .h_harmonic_common import CORRECTION_LIMIT, HarmonicHFormulation, phasor_scalars
from .renderer import MAGNETIC_H_AC_FIELD_INFOS

_VECTORS = ('B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'E_z')
H_AC_FIELD_NAMES = ('B_abs', *(f'{name}_{part}' for name in _VECTORS for part in ('re', 'im')), 'J_abs', 'q_loss',
                    'w_mag')
PORT_LIMIT = 1e-4   # |V of the field - V of the circuit| / the voltage scale above which a solve raises


@dataclass(eq=False)
class HarmonicExternalField:
    """Uniform applied flux density of peak amplitudes flux = (B_x, B_y) [T] and phases [rad] per component."""
    name: str
    flux: tuple
    phases: tuple

    def parts(self) -> list:
        """[(real (B_x, B_y), complex factor)] whose sum is the phasor: one part while the components are in phase or
        in opposition (a field of constant direction), else one per component."""
        (x, y), (first, second) = self.flux, (cmath.exp(1j * phase) for phase in self.phases)
        if x == 0.0 or y == 0.0:
            return [(self.flux, second if x == 0.0 else first)]
        relative = second / first
        if abs(relative.imag) <= 1e-12:
            return [((x, math.copysign(1.0, relative.real) * y), first)]
        return [((x, 0.0), first), ((0.0, y), second)]


@dataclass(eq=False)
class HarmonicConductor(TransportConductor):
    """TransportConductor of the peak current amplitude [A] at a phase [rad] (drive 'circuit': of the external circuit's
    current phasor); current, multiplier and voltage of the latest solve are complex, loss is the time average [W per
    depth unit]."""
    phase: float = 0.0

    @property
    def phasor(self) -> complex:
        """Peak current of the drawn part [A] (the joined conductor's / joined; drive 'circuit': the latest circuit
        current)."""
        if self.drive == 'circuit':
            return complex(self.circuit_current) / self.joined
        return self.amplitude * cmath.exp(1j * self.phase) / self.joined


class MagneticHACFEMPhysics(HarmonicHFormulation, MagneticHTransientFEMPhysics):
    """Time-harmonic H formulation at one frequency (module header); quasi-static solver contract (dt_limit inf,
    re-solves only after a change)."""

    type_label = 'magnetic_fields_h_ac'
    time_domain_type = 'magnetic_fields_h_transient'
    probe_components = H_AC_FIELD_NAMES
    conductor_state = ('current', 'multiplier', 'voltage', 'loss', 'circuit_current')

    def __init__(self, domain, frequency: float, thickness: float = 1.0,
                 air_resistivity: float = DEFAULT_AIR_RESISTIVITY, axisymmetric=False, host_solver=None):
        super().__init__(domain, frequency, thickness=thickness, air_resistivity=air_resistivity,
                         axisymmetric=axisymmetric, host_solver=host_solver)

    def renderer(self):
        return FEMFieldRenderer(self, 'magnetic', MAGNETIC_H_AC_FIELD_INFOS, self._time_label)

    # --- features -----------------------------------------------------------
    def add_external_field(self, name, B_x, B_y, phase_x=0.0, phase_y=0.0) -> HarmonicExternalField:
        """Uniform applied field of peak amplitudes (B_x, B_y) [T] and phases [deg] per component; one per physics."""
        if self.external is not None:
            raise ValueError(f"{self._label()}: one external_field per physics ('{self.external.name}' exists)")
        flux, phases = (float(B_x), float(B_y)), (math.radians(phase_x), math.radians(phase_y))
        if not all(math.isfinite(value) for value in (*flux, *phases)):
            raise ValueError(f"{self._label()}: external_field '{name}' needs finite B_x, B_y and phases, got {flux} "
                             f'T, {phases} rad')
        self.external = HarmonicExternalField(name, flux, phases)
        self._built = False
        return self.external

    def add_conductor(self, name, mask, current=0.0, phase=0.0, drive='current') -> HarmonicConductor:
        """Net current of peak amplitude `current` [A] at `phase` [deg] along +z (axisymmetric +phi) through the masked
        elements (sigma_dc > 0, in parallel); 0: an isolated conductor. drive 'circuit': the current phasor of the X
        element naming `name` in the external circuit (self.circuit, set before finalize; current and phase unused).
        The rules of the transient add_conductor."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: conductors are added before the first solve')
        if drive not in CONDUCTOR_DRIVES:
            raise ValueError(f"{self._label()}: conductor '{name}' drive must be one of {CONDUCTOR_DRIVES}, got "
                             f'{drive!r}')
        if not (math.isfinite(float(current)) and math.isfinite(float(phase))):
            raise ValueError(f"{self._label()}: conductor '{name}' needs a finite current and phase, got {current} A, "
                             f'{phase} deg')
        conductor = HarmonicConductor(name, self._mask(mask, f"conductor '{name}'"),
                                      0.0 if drive == 'circuit' else float(current), None, drive=drive,
                                      phase=math.radians(float(phase)))
        self.conductors.append(conductor)
        self._built = False
        return conductor

    def check_stress_surface(self, total):
        """Keep a force_calculation body (model.definition_force.ForceTotal) for the check that its surface reads no
        element of an infinite-element layer or beyond it (here and in _bind_infinite); returns it."""
        return MagneticHTransientFEMPhysics.add_step_recorder(self, total)   # (the mixin hides it: no steps here)

    # --- build ----------------------------------------------------------------
    def _bind_held(self) -> None:
        self._superpose(super()._bind_held, ('_external_profile', '_lift_unit', '_lift_current', '_lift_mass',
                                             '_interface_load', '_lift_load'))

    # --- solve ----------------------------------------------------------------
    def _assemble(self) -> None:
        """The operator K_rho + j omega M, held rows and columns the identity x the mean free diagonal, on the tie
        classes' roots beside periodic conditions (as the transient _tangent)."""
        blocks = (1j * self.omega * self._mass_blocks + self._rho[:, None, None] * self._curl_outer) * self._block_mask
        matrix = blocks_csr(self.dofs, self._rows, blocks)
        diagonal = matrix.diagonal()
        if self._held.size:
            diagonal[self._held] = complex(np.mean(diagonal[self._free])) if self._free.any() else 1.0
        matrix.setdiag(diagonal)
        self._matrix = matrix if self._reduction is None else self._reduction.reduce(matrix)
        self._revision += 1
        if self.circuit is not None:   # its cached port responses belong to the old operator
            self.circuit.operator_changed()

    def _solve(self, matrix, rhs, revision, reference=0.0) -> np.ndarray:
        """As the transient's; a recycled solve starts from 0: the latest solution belongs to another right-hand side
        (a correction is orders of magnitude smaller than the field before it)."""
        self._factor.last_solution = None
        return super()._solve(matrix, rhs, revision, reference=reference)

    def _phasor_residual(self, values, loads=True) -> tuple:
        """(r(h) of the module header on every edge, J per element; in an infinite-element layer that of h - g); loads
        False: the linear part K h (no applied field) and its J."""
        current = self._current(values, self._lift_current if loads else None)
        residual = 1j * self.omega * (self._mass @ values) + scatter_local(
            self.dofs.n_dofs, self._element_dofs, (self._weight * self._rho * current)[:, None] * self._curl_weights)
        if loads and self._lift_load is not None:
            residual += 1j * self.omega * self._lift_load
        if loads and self._cut_load is not None:
            residual -= 1j * self.omega * self._cut_load
        return residual, current

    def _free_solve(self, rhs) -> np.ndarray:
        return self._solve(self._matrix, rhs, self._revision)

    def _constrained_update(self, update, values, currents) -> np.ndarray:
        """h_harmonic_common: C^T (values + update) = currents, one row per conductor."""
        columns = self._columns
        if columns.shape[0]:
            responses, schur = self._responses(self._matrix, self._revision)
            update = update - responses.T @ np.linalg.solve(schur, columns @ update - (currents - columns @ values))
            update[~self._free] = 0.0
        return update

    def _multipliers(self, residual) -> np.ndarray:
        """Least-squares multiplier per conductor of a converged residual: residual_free = -C lambda."""
        if not self._columns.shape[0]:
            return np.zeros(0)
        return -(self._columns @ np.where(self._free, residual, 0.0)) / self._counts

    # external circuit (circuit_ports: the transient's, core.circuit protocol)
    def circuit_solve(self, rhs) -> np.ndarray:
        """x = [h (n_dofs); mu (conductors); nu (held edges)] of the bordered system of the module header for rhs = [a
        (n_dofs); b (conductors); d (held edges)] (complex, linear in rhs; nu = a_held - K[held, :] h)."""
        rhs = np.asarray(rhs, dtype=np.complex128)
        n_dofs, n_conductors = self.dofs.n_dofs, len(self.conductors)
        load, currents = rhs[:n_dofs], rhs[n_dofs:n_dofs + n_conductors]

        def residual_of(values):
            return self._phasor_residual(values, loads=False)[0] - load
        values = np.zeros(n_dofs, dtype=np.complex128)
        values[self._held] = rhs[n_dofs + n_conductors:]
        values = self._corrected_solve(values, currents, residual_of)
        residual = residual_of(values)
        return np.concatenate((values, self._multipliers(residual), -residual[self._held]))

    def _close_circuit(self) -> np.ndarray:
        """h of the field and the external circuit solved together (FieldCircuit.solve_harmonic, which sets the
        conductors' circuit currents): right-hand side = minus the loads (r at h = 0), the prescribed currents and the
        held values without the circuit conductors."""
        loads = self._phasor_residual(np.zeros(self.dofs.n_dofs, dtype=np.complex128))[0]
        prescribed = np.where(self._circuit_mask, 0.0, self._drawn_phasors())
        rhs = np.concatenate((-loads, prescribed, self._held_phasors(prescribed)))
        return np.array(self.circuit.solve_harmonic(self, None, rhs)[:self.dofs.n_dofs])

    def _check_ports(self, voltages, current) -> None:
        """RuntimeError when the voltage of a circuit-driven conductor in the final field misses the circuit's by more
        than PORT_LIMIT of its scale: |V| or, larger near a short circuit, the peak of |E| x the path length in the
        conductor (the depth, axisymmetric 2 pi r)."""
        last = self.circuit.last
        closed = {element.device: complex(last[element.name][0]) for element in self.circuit.netlist.devices}
        for k in self._circuit_rows:
            conductor, inside = self.conductors[k], self.conductors[k].positions
            path = self.depth * self._weight[inside] / self._area[inside]
            field = float((path * np.abs(self._rho[inside] * current[inside])).max())
            scale = max(abs(voltages[k]), field)
            error = abs(voltages[k] - closed[conductor.name])
            if error > PORT_LIMIT * scale:
                raise RuntimeError(f"{self._label()}: at {self.frequency:.6g} Hz the voltage of conductor "
                                   f"'{conductor.name}' in the field misses the external circuit's by "
                                   f'{error / scale:.2g} of its scale: the port impedances lost their accuracy to a '
                                   'badly conditioned operator (rho_air / (omega mu0 element area)); lower '
                                   'air_resistivity')

    def _solve_field(self) -> None:
        """h and the multipliers at the frequency (module header; first closed through the external circuit when there
        is one), then the totals, conductor values and fields."""
        if not self._built:
            self._build()
        if self._matrix is None:
            self._assemble()
        if self.circuit is None:
            values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        else:
            values = self._close_circuit()
        currents = self._drawn_phasors()
        self._check_net_phasor(currents)
        values[self._held] = self._held_phasors(currents)
        values = self._corrected_solve(values, currents, lambda field: self._phasor_residual(field)[0])
        residual, current = self._phasor_residual(values)
        multipliers = self._multipliers(residual)
        voltages = self.depth * (self._conductor_profiles @ residual[self._held] - multipliers)
        if self._circuit_rows.size:
            self._check_ports(voltages, current)
        density = 0.5 * self._rho * np.abs(current) ** 2                      # W/m^3 per window element
        for conductor, *results in zip(self.conductors, currents, multipliers, voltages):
            conductor.current, conductor.multiplier, conductor.voltage = (complex(value) for value in results)
            conductor.loss = float(self._weight[conductor.positions] @ density[conductor.positions])
        self.values, self._element_current = values, current
        self._set_totals(values, current, density, residual, multipliers, currents)
        self._set_phasor_fields(values, current, density)
        self.n_steps += 1
        self._dirty = False

    def _check_net_phasor(self, currents) -> None:
        """ValueError when the drawn transport currents beside the infinite-element layer do not sum to zero (planar,
        no odd mirror plane: _net_zero); circuit currents to the accuracy of the coupled solve."""
        net = abs(complex(currents.sum()))
        relative, absolute = (CORRECTION_LIMIT, CIRCUIT_CURRENT_ATOL) if self._circuit_rows.size else (1e-12, 0.0)
        if self._net_zero and net > relative * float(np.abs(currents).sum()) + absolute:
            raise ValueError(f'{self._label()}: the current phasors beside the infinite-element layer sum to {net:.6g} '
                             'A in the window: a net current in planar 2D has a field decaying as 1 / r and a '
                             'logarithmically divergent inductance (no open-space limit). Give the conductors currents '
                             'summing to zero (a go and a return conductor), or truncate the window without the layer')

    def _set_totals(self, values, current, density, residual, multipliers, currents) -> None:
        """_totals: loss, its part in non-conducting elements, magnetic energy and complex input power (module header)
        of the drawn window per depth unit; a warning when the air carries a visible share of the loss."""
        omega, conjugate = self.omega, values.conj()
        loss = float(self._weight @ density)
        insulating = self._host_material('sigma_dc_xx') <= 0.0
        air_loss = float(self._weight[insulating] @ density[insulating])
        energy = 0.25 * float(np.real(conjugate @ (self._mass @ values)))
        power = -complex(multipliers @ currents.conj()) + complex(conjugate[self._held] @ residual[self._held])
        if self._cut_load is not None:
            power += 1j * omega * complex(conjugate @ self._cut_load)
        if self._lift_unit is not None:
            lift, mass = self._lift_unit, self._lift_mass   # g, M_layer g
            stored = float(np.real(lift.conj() @ mass))
            energy += 0.25 * (stored - 2.0 * float(np.real(mass.conj() @ values)))
            power -= (1j * omega * (complex(conjugate @ self._interface_load) + complex(mass.conj() @ values) - stored)
                      + complex((self._weight * self._rho * self._lift_current.conj()) @ current))
        self._totals = {'loss': loss, 'air_loss': air_loss, 'energy': energy, 'power': 0.5 * power}
        if not insulating.all():
            self._warn_air_loss(loss, air_loss)

    def _set_phasor_fields(self, values, current, density) -> None:
        """Element fields of a solve (0 in an infinite-element layer and beyond it: the mapped, reduced field)."""
        local = values[self._element_dofs]
        field = np.einsum('mk,mkc->mc', local, self._mean_operator)
        weight = np.where(self._weight > 0.0, self._weight, 1.0)
        stored = 0.25 * np.einsum('mi,mij,mj->m', local.conj(), self._mass_blocks, local, optimize=True).real / weight
        electric = self._rho * current
        hidden = self._hidden_positions
        if hidden.size:
            current, density = current.copy(), density.copy()
            for array in (field, stored, electric, current, density):
                array[hidden] = 0.0
        flux = self._mu * field
        columns = {'B_abs': np.sqrt(np.sum(np.abs(flux) ** 2, axis=1)), 'J_abs': np.abs(current), 'q_loss': density,
                   'w_mag': stored}
        for name, phasor in zip(_VECTORS, (flux[:, 0], flux[:, 1], field[:, 0], field[:, 1], current, electric)):
            columns[f'{name}_re'], columns[f'{name}_im'] = phasor.real, phasor.imag
        self._write_fields(columns)

    # --- results ----------------------------------------------------------------
    def host_stress_fields(self) -> tuple:
        """((B_x, B_y), (H_x, H_y)) host complex128 peak phasors per mesh element of the latest solve (element means;
        body_force.magnetic_force_fields takes the time average of their stress)."""
        phasor = self._phasor_field
        return (phasor('B_x'), phasor('B_y')), (phasor('H_x'), phasor('H_y'))

    def _magnetisation(self, positions, touched) -> tuple:
        """Complex phasors of the transient's region magnetisation (linear in J)."""
        current = self._element_current
        try:
            self._element_current = current.real
            real = super()._magnetisation(positions, touched)
            self._element_current = current.imag
            imaginary = super()._magnetisation(positions, touched)
        finally:
            self._element_current = current
        return tuple(complex(*parts) for parts in zip(real, imaginary))

    def scalars(self) -> dict:
        """Time averages for the depth, the mirror images and the periodic copies: loss_power, air_loss_power (its part
        in elements without sigma_dc), input_power [W], reactive_power [var] (Im S = 2 omega magnetic_energy),
        magnetic_energy [J], power_balance_error (|S - loss_power - 2 j omega magnetic_energy| / |S|, 0 without a
        drive); per conductor <name>_current, _voltage (peak phasors _re / _im, the joined conductor's), _resistance
        [Ohm], _inductance [H] of V / I (NaN for a current 0), _loss [W], _magnetization_x / _y (_re / _im
        [A/m]: the transient's region moment); {} before a solve."""
        if self.n_steps == 0:
            return {}
        if not self._built:   # a restored solution: the region faces and factors of the current features
            self._build()
        values = self._power_scalars(self.depth * self.window_mirror_factor)
        for conductor, touched, copies in zip(self.conductors, self._region_faces, self._region_copies):
            name, current = conductor.name, conductor.current * conductor.joined
            moment = self._magnetisation(conductor.positions, touched)
            values.update(phasor_scalars(name, {'current': current, 'voltage': conductor.voltage,
                                                'magnetization_x': moment[0], 'magnetization_y': moment[1]}))
            values.update(self._impedance_scalars(name, current, conductor.voltage))
            values[f'{name}_loss'] = (self.depth * touch_factor(self.mirror_faces, touched) * copies
                                      * conductor.loss)
        return values
