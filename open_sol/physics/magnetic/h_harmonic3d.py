"""magnetic_fields_h_ac_3d (MagneticHACFEMPhysics3D): the time-harmonic 3D H formulation on a tetrahedron mesh for
linear conductors: uniform applied fields, currents through conductors that cross the window or close to rings
(prescribed, from a voltage around a ring or from an external circuit), face conditions and model mirror planes of
magnetic_fields_h_transient_3d at one frequency.

Phasors: exp(+j omega t), peak amplitudes, as magnetic_fields_ac_3d: X(t) = Re(X e^{j omega t}); an impedance of
positive reactance is inductive. The discretisation is the transient solver's own (h_formulation3d, whose module
header holds the symbols, the held outer edges, the conductors' patches and rings, the mirror planes and what is refused
there): Whitney circulations h_e, J_K = curl H constant per tetrahedron, the air_resistivity floor. This class takes its
geometry, features and build and replaces the time stepping, d/dt -> j omega in j omega mu H + curl(rho curl H) = 0:

    r0(h) = j omega M h + sum_K |K| C_K (rho_K J_K),   J_K = C_K^T h

    free edges: r0(h) - C_e^T V_e = C^T V,   C h = I,   h_held = the applied field + sum_c I_c p_c

M: the Whitney mass at mu0 mu_dc (real, diagonal), C_K (6, 3) the element curls, rho_K = 1 / sigma_dc per axis or
air_resistivity. C: one row per ring with its prescribed drawn current I (the signed rim edges of its section), V the
electromotive force of its drive; C_e: the rows of the rings of drive 'voltage', V_e = their prescribed electromotive
force / series, a load only (0: short-circuited), their drawn current C_e h a result; p_c: the line-field profile of a
conductor crossing the window per drawn ampere (no multiplier: the held boundary carries its current). The operator K
= j omega M + K_rho is complex symmetric (one LDL^T of the free-free block through the 'linear' role; after a change
of frequency or material GMRES on the kept factor); rings by the Schur complement S = C Z^T, Z = K_ff^-1 C_f
(_ring_responses, plain transposes). A solve is repeated on its residual (h_harmonic_common, which also holds the
solver contract, the solution state and the refusals of nonlinear laws).

Applied field (B_x e^{j phase_x}, B_y e^{j phase_y}, B_z e^{j phase_z}): the tip of such a field runs on an ellipse in
one plane, so it is the sum of at most two real fields times phase factors (HarmonicExternalField3D.parts). The
transient's binds, linear in the field, run once per part and add up; their checks (mirror planes, closed held faces)
then hold for each part.

Time averages: q_loss = rho |J|^2 / 2 (loss_power its integral), w_mag = (mu H . H*) / 4 (magnetic_energy). With r =
r0 - C^T V - C_e^T V_e on every edge: voltage of a crossing conductor V_c = p_c . r_held, of a ring series x V (the
full loop of a ring cut by odd mirror planes); impedance V_c / I_c = R + j omega L with I_c the joined conductor's
current. Input of the drawn part S = (1/2) [h_held* . r_held + sum_rings V I*] (both kinds of rings): Re S =
loss_power, Im S = 2 omega magnetic_energy; what is missing over |S| is power_balance_error. The magnetic moment and
the magnetisations are the complex phasors of the transient's integrals (1/2) int (r - r_c) x J dV.

External circuit (h_harmonic_common; conductors of drive 'circuit', crossing or rings, are the X elements of
solver.circuit, I from n+ into the conductor = its positive sense, that of the joined conductor): circuit_solve is

    K h + C^T mu + B nu = a,   C h = b,   h_held = d        (B: the held edges, nu their reaction)

with a = C_e^T V_e for the open-circuit voltages V0 (b, d: the prescribed currents and the applied field) and one port
per conductor for the impedance matrix Z (symmetric): crossing [0; 0; p_c / joined], V_c = -p_c . nu = p_c . r_held;
ring [0; e_c / joined; 0], V_c = -series mu_c (the transient's circuit_ports). The network solves V = Z I + V0.

Not here, refused by the methods below: periodic / sector conditions, infinite elements. Drive 'voltage' of a conductor
that crosses the window raises at the build (as the transient). Linear materials only: h_harmonic_common."""
import cmath
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.mirror import touch_factor
from ...fem.assembly import scatter_local
from ...fem.renderer3d import LagrangeSampleRenderer
from .h_formulation import DEFAULT_AIR_RESISTIVITY
from .h_formulation3d import (ASSEMBLY_CHUNK, CONDUCTIVITY_NAMES, H3_CONDUCTOR_DRIVES, RING_AXES,
                              MagneticHTransientFEMPhysics3D, TransportConductor3D)
from .h_harmonic_common import HarmonicHFormulation, phasor_scalars
from .renderer import MAGNETIC_H_AC_3D_FIELD_INFOS

_VECTORS = tuple(f'{name}_{axis}' for name in 'BHJE' for axis in 'xyz')
H3_AC_FIELD_NAMES = ('B_abs', *(f'{name}_{part}' for name in _VECTORS for part in ('re', 'im')), 'J_abs', 'q_loss',
                     'w_mag')
PART_TOLERANCE = 1e-12   # x the largest component: a smaller part of the applied phasor is round-off of its phases


@dataclass(eq=False)
class HarmonicExternalField3D:
    """Uniform applied flux density of peak amplitudes flux = (B_x, B_y, B_z) [T] and phases [rad] per component."""
    name: str
    flux: tuple
    phases: tuple

    def parts(self) -> list:
        """[(real (B_x, B_y, B_z), complex factor)] whose sum is the phasor: the real and the imaginary part after the
        phase of the first component that is not 0 is taken out; one part while that leaves no imaginary part (a field
        of constant direction). A component of amplitude 0 is exactly 0 in both."""
        flux = np.array(self.flux)
        if not flux.any():
            return [(self.flux, 1.0 + 0.0j)]
        first = int(np.flatnonzero(flux)[0])
        factor = cmath.exp(1j * self.phases[first])
        turned = flux * np.exp(1j * (np.array(self.phases) - self.phases[first]))
        limit = PART_TOLERANCE * float(np.abs(flux).max())
        parts = []
        for part, weight in ((turned.real, factor), (turned.imag, 1j * factor)):
            part = np.where(np.abs(part) > limit, part, 0.0)
            if part.any():
                parts.append((tuple(part.tolist()), weight))
        return parts


@dataclass(eq=False)
class HarmonicConductor3D(TransportConductor3D):
    """TransportConductor3D of the peak amplitude (current [A], drive 'voltage': voltage around the full loop [V]) at a
    phase [rad] (drive 'circuit': the external circuit's current phasor); current and voltage of the latest solve are
    complex, loss is the time average [W] of the drawn part."""
    phase: float = 0.0

    @property
    def phasor(self) -> complex:
        """Peak current set on the drawn part [A] (the joined conductor's / joined; drive 'circuit': the latest circuit
        current; 0 with drive 'voltage': the current is a result)."""
        if self.drive == 'circuit':
            return complex(self.circuit_current) / self.joined
        if self.drive == 'voltage':
            return 0j
        return self.amplitude * cmath.exp(1j * self.phase) / self.joined

    @property
    def emf_phasor(self) -> complex:
        """Drive 'voltage': the peak electromotive force of the drawn part of the loop [V]."""
        return self.amplitude * cmath.exp(1j * self.phase) / self.series


class MagneticHACFEMPhysics3D(HarmonicHFormulation, MagneticHTransientFEMPhysics3D):
    """Time-harmonic 3D H formulation at one frequency (module header); quasi-static solver contract (dt_limit inf,
    re-solves only after a change)."""

    type_label = 'magnetic_fields_h_ac_3d'
    time_domain_type = 'magnetic_fields_h_transient_3d'
    probe_components = H3_AC_FIELD_NAMES
    current_axes = (3,)
    conductor_state = ('current', 'voltage', 'loss', 'circuit_current')

    def __init__(self, domain, frequency: float, air_resistivity: float = DEFAULT_AIR_RESISTIVITY, host_solver=None):
        super().__init__(domain, frequency, air_resistivity=air_resistivity, host_solver=host_solver)

    def renderer(self):
        return LagrangeSampleRenderer(self, 'magnetic', MAGNETIC_H_AC_3D_FIELD_INFOS, self._time_label)

    # --- features -----------------------------------------------------------
    def add_external_field(self, name, B_x, B_y, B_z, phase_x=0.0, phase_y=0.0,
                           phase_z=0.0) -> HarmonicExternalField3D:
        """Uniform applied field of peak amplitudes (B_x, B_y, B_z) [T] and phases [deg] per component, held as n x H =
        n x B / mu0 on the default outer faces; one per physics."""
        if self.external is not None:
            raise ValueError(f"{self._label()}: one external_field per physics ('{self.external.name}' exists)")
        flux = (float(B_x), float(B_y), float(B_z))
        phases = tuple(math.radians(phase) for phase in (phase_x, phase_y, phase_z))
        if not all(math.isfinite(value) for value in (*flux, *phases)):
            raise ValueError(f"{self._label()}: external_field '{name}' needs finite B_x, B_y, B_z and phases, got "
                             f'{flux} T, {phases} rad')
        self.external = HarmonicExternalField3D(name, flux, phases)
        self._built = False
        return self.external

    def add_conductor(self, name, mask, current=0.0, phase=0.0, ring_axis='auto',
                      drive='current', voltage=0.0) -> HarmonicConductor3D:
        """Net current of peak amplitude `current` [A] at `phase` [deg] through the masked elements (sigma_dc > 0, in
        parallel), which cross the window or close to a ring: the rules of the transient add_conductor; 0: no net
        current (a ring: an open turn). drive 'circuit': the current phasor of the X element naming `name` in the
        external circuit (self.circuit, set before finalize; current, voltage and phase unused). drive 'voltage'
        (rings): the electromotive force of peak amplitude `voltage` [V] at `phase` around the full loop, 0 =
        short-circuited."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: conductors are added before the first solve')
        if drive not in H3_CONDUCTOR_DRIVES:
            raise ValueError(f"{self._label()}: conductor '{name}' drive must be one of {H3_CONDUCTOR_DRIVES}, got "
                             f'{drive!r}')
        if ring_axis not in RING_AXES:
            raise ValueError(f"{self._label()}: conductor '{name}' ring_axis must be one of {RING_AXES}, got "
                             f'{ring_axis!r}')
        if not all(math.isfinite(float(value)) for value in (current, voltage, phase)):
            raise ValueError(f"{self._label()}: conductor '{name}' needs a finite current, voltage and phase, got "
                             f'{current} A, {voltage} V, {phase} deg')
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.shape != self.window.shape or not (mask & self.window).any():
            raise ValueError(f"{self._label()}: conductor '{name}' selects no window element")
        amplitude = {'current': float(current), 'voltage': float(voltage)}.get(drive, 0.0)
        conductor = HarmonicConductor3D(name, mask, amplitude, None, drive=drive, axis=ring_axis,
                                        phase=math.radians(float(phase)))
        self.conductors.append(conductor)
        self._built = False
        return conductor

    def add_periodic_condition(self, condition) -> None:
        raise ValueError(f'{self._label()}: periodic / sector conditions are not supported (magnetic_fields_ac_3d and '
                         f'{self.time_domain_type} take them)')

    def set_infinite_elements(self, *args, **kwargs):
        raise ValueError(f'{self._label()}: infinite elements are not supported (magnetic_fields_ac_3d and '
                         f'{self.time_domain_type} take them): keep the outer faces several object sizes away')

    # --- build ----------------------------------------------------------------
    def _bind_held(self) -> None:
        """The transient's per part of the applied field; the conductor rows of its constrained rings, of the circuit's
        ports and of the rings of drive 'voltage', whose electromotive forces are the load _emf_load (None: all 0)."""
        self._superpose(super()._bind_held, ('_external_profile',))

        def rows(selected):
            return np.array([k for k, conductor in enumerate(self.conductors) if selected(conductor)], dtype=np.int64)
        self._ring_rows = rows(lambda conductor: conductor.ring and conductor.drive != 'voltage')   # = _constrained
        self._emf_rows = rows(lambda conductor: conductor.drive == 'voltage')   # (a crossing one raised)
        self._circuit_rows = rows(lambda conductor: conductor.drive == 'circuit')
        self._circuit_mask = np.zeros(len(self.conductors), dtype=bool)
        self._circuit_mask[self._circuit_rows] = True
        self._emf_load = None
        for conductor in (self.conductors[k] for k in self._emf_rows):
            if conductor.amplitude != 0.0:
                if self._emf_load is None:
                    self._emf_load = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
                edges, signs = conductor.section
                self._emf_load[edges] += conductor.emf_phasor * signs

    # --- solve ----------------------------------------------------------------
    def _assemble(self) -> None:
        """The free-free block of K_rho + j omega M from the build's data arrays; the rings' responses follow the
        revision."""
        self._matrix = self._reduced(1j * self.omega * self._mass_data + self._curl_data)
        self._revision += 1
        self._step_operator = (self._matrix, self._revision)   # _ring_responses reads it
        if self.circuit is not None:   # its cached port responses belong to the old operator
            self.circuit.operator_changed()

    def _solve(self, matrix, rows, revision, reference=0.0) -> np.ndarray:
        """Complex free-set solution for free-set rows (the transient's keeps the real part). A recycled solve starts
        from 0: the latest solution belongs to another right-hand side (a correction is orders of magnitude smaller)."""
        self._factor.last_solution = None
        rows = np.asarray(rows, dtype=np.complex128)   # (the rings' section rows are real)
        return np.asarray(to_host(self._factor.solve(matrix, rows, revision, reference=reference)))

    def _phasor_residual(self, values, loads=True) -> tuple:
        """(r0(h) - C_e^T V_e of the module header on every edge, J (m, 3)); loads False: the linear part r0(h)."""
        current = self._current(values)
        local = np.einsum('mkc,mc->mk', self._curls, self._rho * current) * self._volume[:, None]
        residual = (1j * self.omega * (self._mass @ values)
                    + scatter_local(self.dofs.n_dofs, self._element_dofs, local))
        if loads and self._emf_load is not None:
            residual -= self._emf_load
        return residual, current

    def _free_solve(self, rhs) -> np.ndarray:
        update = np.zeros(rhs.size, dtype=np.complex128)
        update[self._free_index] = self._solve(self._matrix, rhs[self._free_index], self._revision)
        return update

    def _constrained_update(self, update, values, currents) -> np.ndarray:
        """h_harmonic_common: C (values + update) = currents, one row per ring."""
        if self._constrained:
            responses, schur = self._ring_responses()
            sections = self._sections
            multipliers = np.linalg.solve(schur, sections @ update - (currents - sections @ values))
            update[self._free_index] -= multipliers @ responses
        return update

    def _constraint_currents(self, drawn) -> np.ndarray:
        """h_harmonic_common: one row per ring with a prescribed current."""
        return drawn[self._ring_rows]

    def _split_forces(self, residual) -> tuple:
        """(V of the drawn part of each constrained ring, r = residual - C^T V) of a converged residual."""
        if not self._constrained:
            return np.zeros(0, dtype=np.complex128), residual
        forces = self._ring_voltages(residual)
        return forces, residual - forces @ self._sections

    # external circuit (h_harmonic_common; circuit_ports: the transient's)
    def _reactions(self, residual) -> tuple:
        """h_harmonic_common: mu = -V per constrained ring, nu = a_held - K[held, :] h - C_held^T mu."""
        forces, residual = self._split_forces(residual)
        return -forces, -residual[self._held]

    def _field_voltage(self, conductor, current) -> float:
        """h_harmonic_common: the path is the diagonal of the conductor's bounding box (x series: below the length of a
        ring), a scale only."""
        inside = conductor.positions
        points = self.domain.mesh.points[self.domain.mesh.tets[self.elements[inside]].ravel()]
        path = float(np.linalg.norm(np.ptp(points, axis=0))) * conductor.series
        return path * float(np.linalg.norm(self._rho[inside] * current[inside], axis=1).max())

    def _solve_field(self) -> None:
        """h at the frequency (module header; first closed through the external circuit when there is one), then the
        conductor values, totals and fields."""
        if not self._built:
            self._build()
        if self._matrix is None:
            self._assemble()
        if self.circuit is None:
            values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        else:
            values = self._close_circuit()
        drawn = self._drawn_phasors()   # (after the circuit set its currents)
        rings = self._constraint_currents(drawn)
        values[self._held] = self._held_phasors(drawn)
        values = self._corrected_solve(values, rings, lambda field: self._phasor_residual(field)[0])
        residual, current = self._phasor_residual(values)
        forces, residual = self._split_forces(residual)
        voltages = self._conductor_profiles @ residual[self._held]
        power = complex(values[self._held].conj() @ residual[self._held]) + complex(forces @ rings.conj())
        for k, force in zip(self._ring_rows, forces):   # (the line-field profile of a ring is 0)
            voltages[k] = force * self.conductors[k].series
        for k in self._emf_rows:   # their current is a result
            conductor = self.conductors[k]
            edges, signs = conductor.section
            drawn[k], voltages[k] = signs @ values[edges], conductor.emf_phasor * conductor.series
            power += conductor.emf_phasor * complex(drawn[k]).conjugate()
        if self._circuit_rows.size:
            self._check_ports(voltages, current)
        density = 0.5 * np.einsum('mc,mc->m', self._rho, np.abs(current) ** 2)   # W/m^3 per window element
        for conductor, drawn_current, voltage in zip(self.conductors, drawn, voltages):
            conductor.current, conductor.voltage = complex(drawn_current), complex(voltage)
            conductor.loss = float(self._volume[conductor.positions] @ density[conductor.positions])
        self.values, self._element_current = values, current
        self._set_totals(values, density, power)
        self._set_phasor_fields(values, current, density)
        self.n_steps += 1
        self._dirty = False

    def _set_totals(self, values, density, power) -> None:
        """_totals of the drawn window: loss, its part in non-conducting elements, magnetic energy, complex input power
        (power: twice it); a warning when the air carries a visible share of the loss."""
        insulating = np.ones(self.elements.size, dtype=bool)
        for name in CONDUCTIVITY_NAMES:
            insulating &= self._host_material(name) <= 0.0
        loss = float(self._volume @ density)
        air_loss = float(self._volume[insulating] @ density[insulating])
        energy = 0.25 * float(np.real(values.conj() @ (self._mass @ values)))
        self._totals = {'loss': loss, 'air_loss': air_loss, 'energy': energy, 'power': 0.5 * power}
        if not insulating.all():
            self._warn_air_loss(loss, air_loss)

    def _set_phasor_fields(self, values, current, density) -> None:
        """Element fields of a solve."""
        local = values[self._element_dofs]
        field = np.einsum('mk,mkc->mc', local, self._mean_operator)
        stored = np.empty(self.elements.size)
        for start in range(0, stored.size, ASSEMBLY_CHUNK):
            chunk = np.arange(start, min(start + ASSEMBLY_CHUNK, stored.size))
            product = np.einsum('mij,mj->mi', self._mass_blocks(chunk, self._mu[chunk]), local[chunk])
            stored[chunk] = 0.25 * np.einsum('mi,mi->m', local[chunk].conj(), product).real / self._volume[chunk]
        flux = self._mu * field
        columns = {'B_abs': np.sqrt(np.sum(np.abs(flux) ** 2, axis=1)),
                   'J_abs': np.sqrt(np.sum(np.abs(current) ** 2, axis=1)), 'q_loss': density, 'w_mag': stored}
        for name, vector in zip('BHJE', (flux, field, current, self._rho * current)):
            for index, axis in enumerate('xyz'):
                columns[f'{name}_{axis}_re'] = vector[:, index].real
                columns[f'{name}_{axis}_im'] = vector[:, index].imag
        self._write_fields(columns)

    # --- results ----------------------------------------------------------------
    def host_stress_fields(self) -> tuple:
        """((B_x, B_y, B_z), (H_x, H_y, H_z)) host complex128 peak phasors per mesh element of the latest solve
        (element means; body_force.magnetic_force_fields takes the time average of their stress)."""
        return (tuple(self._phasor_field(f'B_{axis}') for axis in 'xyz'),
                tuple(self._phasor_field(f'H_{axis}') for axis in 'xyz'))

    def _moment_phasors(self, prefix, positions, centre, touched, volume=1.0) -> dict:
        """{<prefix>_x / _y / _z: phasor} of the transient's _unfolded_moment / volume (nan in both parts where that is
        an infinite row of images)."""
        moment = self._unfolded_moment(positions, centre, touched) / volume
        return {f'{prefix}_{axis}': complex(math.nan, math.nan) if np.isnan(value) else complex(value)
                for axis, value in zip('xyz', moment)}

    def scalars(self) -> dict:
        """Time averages with the mirror images: loss_power, air_loss_power (its part in elements without sigma_dc),
        input_power [W], reactive_power [var] (Im S = 2 omega magnetic_energy), magnetic_energy [J],
        power_balance_error; magnetic_moment_x / _y / _z (_re / _im [A m^2]) of the unfolded window about its centre,
        air currents included; per conductor <name>_current, _voltage (peak phasors _re / _im, the joined conductor's; a
        ring's voltage: around the full loop), _resistance [Ohm], _inductance [H] of V / I (NaN for a current 0), _loss
        [W], _magnetization_x / _y / _z (_re / _im [A/m], about its centroid, of the region joined with its images); {}
        before a solve."""
        if self.n_steps == 0:
            return {}
        if not self._built:   # a restored solution: the region positions of the current features
            self._build()
        values = self._power_scalars(self.window_mirror_factor)
        window = self._moment_phasors('moment', np.arange(self.elements.size), self._window_centre, self.mirror_faces)
        values.update(phasor_scalars('magnetic', window))
        for conductor in self.conductors:
            name, current = conductor.name, conductor.current * conductor.joined
            scale = touch_factor(self.mirror_faces, conductor.reached)
            volume = self._volume[conductor.positions]
            size = float(volume.sum())
            centre = (volume @ self._centroids[conductor.positions]) / size
            moments = self._moment_phasors('magnetization', conductor.positions, centre, conductor.reached,
                                           scale * size)
            values.update(phasor_scalars(name, {'current': current, 'voltage': conductor.voltage, **moments}))
            values.update(self._impedance_scalars(name, current, conductor.voltage))
            values[f'{name}_loss'] = scale * conductor.loss
        return values
