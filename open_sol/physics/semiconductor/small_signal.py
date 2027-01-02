"""Small-signal (AC) analysis of a converged drift-diffusion state (host numpy, complex128): the Newton Jacobian J of
the DC operating point and the carrier storage M, (J + j omega M) dx = b per frequency (exp(+j omega t)) with the AC
contact / gate voltages on the held unknowns and / or a modulated pair generation on the free carrier rows, and the
terminal currents (conduction + displacement: terminal_currents.LinearCurrents); one complex factor per frequency on
the core's 'linear' sparse direct solver. With an external circuit (circuit_drive.CircuitDrive) the driven terminals'
AC voltages are the circuit's phasors."""
# Equations (scaled as the Newton system): continuity rows F_n = net particle outflow + V (R - G) and the transient
# V d(n - N_D+)/dt + F_n = 0 (dopant ionisation instantaneous), so M_nn = V (1 - dN_D+ / dn) on free n rows (holes
# alike); Poisson rows are quasi-static (M = 0). Held rows stay identity rows carrying their AC values (contacts: du =
# V_ac / V_T, carriers 0; gates: du = V_ac / V_T). Terminal current out of a contact into the device: the electron /
# hole reactions -q C_s sum F_n, +q C_s sum F_p of its sites plus the displacement current j omega q C_s sum V r_psi
# (the D flux out of the held region), taken as the equal weighted sum over every face (terminal_currents header), which
# the round-off of the contact does not reach; a gate: the displacement current alone.
# Generation: a modulation dG of the pair generation puts +V dG on both free carrier rows. Circuit: the solution is x =
# x_0 + sum_k V_k x_k, x_0 for the prescribed drives (driven terminals at 0) and x_k for 1 V on driven terminal k, so
# the device is I = I_0 + Y V at its driven terminals; the circuit linearised at the operating point closes it for V.
# Traps (surface_states): N j omega df = dU_n - dU_p eliminated per frequency, so the site blocks of J at their
# sites change with omega (their stationary values are in J).
# Noise (noise.py): the sensitivities of the terminal currents need one transposed solve per terminal and no drive.
# Laser (core.light): the photon row c x + (S / s + j omega / v_g) sigma = 0 borders it (sigma = ds / s, column b;
# light_emission header), one more solve per frequency; solutions then carry sigma as one more entry behind the sites'.
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE
from ...solvers.cudss_factor import release_factor
from .drift_diffusion import _COUPLED_LAYOUT, COMPONENTS, _PinnedPattern
from .light_emission import LED, PhotonBorder
from .noise import TerminalNoise
from .terminal_currents import LinearCurrents, warn_small_signal


def bandwidth_3db(frequencies, values) -> float:
    """First frequency [Hz] where |values| falls to 1 / sqrt(2) of its value at the lowest frequency (frequencies
    ascending; between samples linear in the logarithms of both); nan when it stays above over the sweep, or without a
    response there."""
    magnitude = np.abs(np.asarray(values))
    frequencies = np.asarray(frequencies, dtype=np.float64)
    if not magnitude.size or not magnitude[0] > 0.0:
        return math.nan
    level = np.log(np.maximum(magnitude / magnitude[0], 1e-300)) + 0.5 * math.log(2.0)   # 0 at the bandwidth
    below = np.flatnonzero(level <= 0.0)
    if not below.size:
        return math.nan
    k = int(below[0])   # >= 1: the first sample is the reference
    share = level[k - 1] / (level[k - 1] - level[k])
    return float(math.exp((1.0 - share) * math.log(frequencies[k - 1]) + share * math.log(frequencies[k])))


class SmallSignalAnalysis:
    """Linearisation of `core` (a DriftDiffusionCore with a converged state) for AC drives contact_ac / gate_ac [V] (one
    per contact / gate, in index order), generation_ac (modulation of the pair generation per site [1/(m^3 s)], None:
    none) and the AC sources of circuit_drive's netlist (None: no circuit); noise_terminals: terminals (contacts, then
    gates) whose current noise each point carries (noise.TerminalNoise; no drive needed); solve(frequency) ->
    SmallSignalPoint."""

    def __init__(self, core, contact_ac, gate_ac, *, generation_ac=None, circuit_drive=None, noise_terminals=()):
        self.core = core
        self.circuit_drive = circuit_drive
        frozen = [name for name, _ in core._lagged_terms() if name != 'surface_mobility']   # misses d mu / d E_perp
        if frozen:
            raise ValueError(f"{core.label()}: the small-signal analysis has no derivative of the lagged terms "
                             f"({', '.join(frozen)}): disable them (of a schottky_contact its tunneling_mass)")
        if core._field_release():   # the field columns of a trap that answers with a delay
            raise ValueError(f'{core.label()}: the small-signal analysis has no field-assisted release of bulk_traps: '
                             "switch field_release off, or use time_stepping 'transient' with a small voltage step")
        state = core._require_state()
        generation = core.converged_state()['generation'] / core.scale
        layout = core.newton_layout
        _, values = core._coupled_system(state, generation)
        if not np.all(np.isfinite(values)):
            raise ValueError(f'{core.label()}: the Jacobian of the DC state is not finite (small-signal analysis)')
        components = core.components   # 3, + the quantum potentials of the density-gradient correction
        pinned = core.pinned_unknowns.ravel()
        self.pattern = core._pattern(layout, components, pinned)
        self.jacobian = self.pattern.csr_values(values)
        self.unknown_scale = core.unknown_scale(state)   # of the factored columns, None: 1
        # reactions of the held rows need their own (unreplaced) Jacobian rows: the same values on the unpinned pattern
        reaction = _PinnedPattern(core._site_graph(), layout, components, np.zeros_like(pinned))   # not cached
        self.reaction_values = np.bincount(reaction.slots, values, reaction.nnz + 1)[:reaction.nnz]
        self.reaction_rows, self.reaction_columns = reaction.slot_rows, reaction.indices
        self.contact_response = LinearCurrents(core, state, values, layout, len(_COUPLED_LAYOUT),
                                               core.terminal_currents().weights)
        # carrier storage on the diagonal slots of the free carrier rows
        terms = core._carrier_terms(state[:, 1], state[:, 2])
        volume = core.cell_area * core.charge_fraction
        storage = np.zeros((core.n_cells, components))
        storage[:, 1] = volume if terms is None or terms.d_donors_dn is None else volume * (1.0 - terms.d_donors_dn)
        storage[:, 2] = volume if terms is None or terms.d_acceptors_dp is None else volume * (1.0 - terms.d_acceptors_dp)
        storage = storage.ravel()
        storage[pinned] = 0.0
        diagonal = np.flatnonzero(self.pattern.indices == self.pattern.slot_rows)
        if diagonal.size != self.pattern.size:
            raise RuntimeError(f'{core.label()}: small-signal pattern without a diagonal entry per row')
        self.storage_slots = diagonal[storage[self.pattern.slot_rows[diagonal]] != 0.0]
        self.storage = storage[self.pattern.slot_rows[self.storage_slots]]
        self._prepare_traps(state, terms)
        # right-hand side: the AC values of the held potentials
        contact_ac = np.asarray(contact_ac, dtype=np.float64)
        gate_ac = np.asarray(gate_ac, dtype=np.float64)
        if contact_ac.size != len(core.contact_names) or gate_ac.size != len(core.gate_names):
            raise ValueError(f'{core.label()}: small-signal drive needs one AC voltage per contact and gate')
        modulated = generation_ac is not None and bool(np.any(generation_ac))
        prescribed = modulated or bool(np.any(contact_ac)) or bool(np.any(gate_ac))
        if not prescribed and not noise_terminals and (circuit_drive is None or not circuit_drive.has_ac_source):
            raise ValueError(f'{core.label()}: no ohmic_contact or gate has an ac_voltage != 0, no generation is '
                             'modulated and no circuit source has an AC value: the small-signal '
                             'analysis has no drive (set one, or leave this physics out of StudySpec.solved_physics to '
                             'run it as a stationary background physics)')
        rhs = np.zeros((core.n_cells, components))
        contacts, gates = core.contact_cells, core.gate_cells
        if contact_ac.size:
            rhs[contacts, 0] = contact_ac[core.contact_index[contacts]] / core.vt
        if gate_ac.size:
            rhs[gates, 0] = gate_ac[core.gate_index[gates]] / core.vt
        if modulated:
            source = core.cell_area * np.asarray(generation_ac, dtype=np.float64) / core.scale
            rhs[:, 1:COMPONENTS] += np.where(core.pinned[:, 1:], 0.0, source[:, None])
        self.rhs = rhs.ravel().astype(np.complex128)
        self.prescribed = prescribed
        self.port_rhs = []   # 1 V on each circuit-driven terminal
        if circuit_drive is not None:
            unit = np.eye(contact_ac.size + gate_ac.size)
            self.port_rhs = [circuit_drive.held_change(unit[port]).ravel().astype(np.complex128)
                             for port in circuit_drive.ports]
        self.contact_ac, self.gate_ac = contact_ac, gate_ac
        # light: the photon row of a laser at the DC state and the output power [W] per scaled change (amplifier: none)
        light = core.light
        if light is not None and light.travelling:
            raise ValueError(f"{core.label()}: the small-signal analysis has no delay of the light along the device: "
                             "use longitudinal 'uniform' for the light_emission")
        self._photons = self._light_gradient = None
        if light is not None and light.solved:
            _, row, column, diagonal = light.photon_system(state)
            self._photons = (row, column.astype(np.complex128), diagonal)
            self._light_gradient = np.zeros(self.rhs.size + 1)
            self._light_gradient[-1] = light.report(core, state)['output_power']   # dP / P = sigma
        elif light is not None and light.mode == LED:
            self._light_gradient = light.output_gradient(state, terms, core.n_intrinsic[light.sites] ** 2)
        self.noise = TerminalNoise(core, state, terms, noise_terminals) if noise_terminals else None
        self._factor = None
        self.factorizations = 0

    def _prepare_traps(self, state, terms) -> None:
        """CSR slots of the traps' site blocks (rows psi, n, p x columns n, p) and their stationary values."""
        core = self.core
        self._traps = None if core.surfaces is None else core.surfaces.traps
        if self._traps is None:
            return
        self._trap_state = (state[:, 0], state[:, 1], state[:, 2], terms)
        components, base = core.components, self._traps.cells * core.components
        keys = self.pattern.slot_rows.astype(np.int64) * self.pattern.size + self.pattern.indices
        order = np.argsort(keys, kind='stable')
        wanted = np.stack([(base + row) * self.pattern.size + base + column for row in range(COMPONENTS)
                           for column in (1, 2)])
        self._trap_slots = order[np.searchsorted(keys, wanted, sorter=order)]
        if components < COMPONENTS or not np.array_equal(keys[self._trap_slots], wanted):
            raise RuntimeError(f'{core.label()}: small-signal pattern without the site blocks of the traps')
        self._trap_dc = self._trap_blocks(None)

    def _trap_blocks(self, omega):
        """(6, cells) Jacobian values of the traps at omega [1/s] (None: stationary) on _trap_slots."""
        core, (u, n, p, terms) = self.core, self._trap_state
        time = None if omega is None else (1j * omega, -1j * omega * core.trap_occupation)
        _, _, _, charge, slope_n, slope_p = self._traps.evaluate(core, u, n, p, terms, time)
        volume = core.cell_area[self._traps.cells]
        return np.stack([-charge[0], -charge[1], *(volume * value for value in (*slope_n[:2], *slope_p[:2]))])

    def release(self) -> None:
        """Free the kept complex factor."""
        release_factor(self._factor)   # SuperLU factors have no release: freed with the reference
        self._factor = None
        if self.noise is not None:
            self.noise.release()

    def solve(self, frequency):
        """SmallSignalPoint at `frequency` [Hz] (> 0)."""
        core = self.core
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{core.label()}: small-signal frequency must be finite and > 0 Hz, got {frequency!r}')
        omega = 2.0 * math.pi * float(frequency)
        pattern = self.pattern
        data = self.jacobian.astype(np.complex128)
        data[self.storage_slots] += 1j * omega * self.storage
        if self._traps is not None:
            data[self._trap_slots] += self._trap_blocks(omega) - self._trap_dc
        if self.unknown_scale is not None:
            data *= self.unknown_scale[pattern.indices]
        row_norm = np.add.reduceat(np.abs(data), pattern.indptr[:-1])
        row_norm = np.where(row_norm > 0.0, row_norm, 1.0)
        data /= row_norm[pattern.slot_rows]
        driven = self.prescribed or bool(self.port_rhs)
        if driven or self.noise.transposes:   # noise alone on cuDSS factorises only A^T
            previous, self._factor = self._factor, None
            self._factor = core.linear_solver.factorize_values(data, pattern.indptr, pattern.indices, real=False,
                                                               previous=previous, defer_check=False)
            self.factorizations += 1
        noise = (None if self.noise is None
                 else self.noise.solve(self, omega, data, row_norm, self._factor))
        if not driven:
            terminals = self.contact_ac.size + self.gate_ac.size
            return self._point(frequency, np.zeros(self.rhs.size, dtype=np.complex128), np.zeros(terminals),
                               np.zeros(terminals), noise=noise)

        border = None

        def solve(rhs):
            solution = np.asarray(self._factor.solve_host(rhs / row_norm), dtype=np.complex128)
            if core.quantum is not None:
                # one refinement: the quantum potential rows (L^2 / w^2 >> 1) leave a backward error of ~1e-3 in rows of
                # small terms, a false contact current that hides the true one at low frequency
                product = data * solution[pattern.indices]
                image = (np.bincount(pattern.slot_rows, product.real, solution.size)
                         + 1j * np.bincount(pattern.slot_rows, product.imag, solution.size))
                solution = solution + self._factor.solve_host(rhs / row_norm - image)
            if self.unknown_scale is not None:
                solution = solution * self.unknown_scale
            if border is not None:
                solution, sigma = border.correct(solution)
                solution = np.append(solution, sigma)
            if not np.all(np.isfinite(solution)):
                raise ValueError(f'{core.label()}: the small-signal solve at {frequency:.6g} Hz is not finite')
            return solution

        if self._photons is not None:
            row, column, diagonal = self._photons
            border = PhotonBorder(row, solve(column), diagonal + 1j * omega / core.light.group_velocity, guard=False)

        def currents_of(solution):
            return self._terminal_currents(omega, solution)

        drive = self.circuit_drive
        if drive is None:
            solution = solve(self.rhs)
            return self._point(frequency, solution, *currents_of(solution), noise=noise)
        ports = [solve(rhs) for rhs in self.port_rhs]
        responses, response_errors = (np.stack(part, axis=1) for part in   # (terminals, ports) [per V]
                                      zip(*(currents_of(port) for port in ports)))
        if self.prescribed:
            solution = solve(self.rhs)
            currents, errors = currents_of(solution)
        else:
            solution = np.zeros(ports[0].size, dtype=np.complex128)
            currents, errors = np.zeros(responses.shape[0], dtype=np.complex128), np.zeros(responses.shape[0])
        circuit, voltages = drive.close_harmonic(omega, responses[drive.ports], currents[drive.ports])
        for voltage, port in zip(voltages, ports):
            solution = solution + voltage * port
        return self._point(frequency, solution, currents + responses @ voltages,
                           errors + response_errors @ np.abs(voltages), circuit, noise)

    def _reactions(self, solution):
        """J x per row of the unpinned Jacobian (complex)."""
        products = self.reaction_values * solution[self.reaction_columns]
        size = self.rhs.size
        return (np.bincount(self.reaction_rows, products.real, size)
                + 1j * np.bincount(self.reaction_rows, products.imag, size))

    def _terminal_currents(self, omega, solution):
        """(complex currents into the device, their errors) per terminal (contacts, then gates; no error there) of a
        solution."""
        core = self.core
        poisson = core.cell_area * self._reactions(solution).reshape(core.n_cells, core.components)[:, 0]
        contacts, errors = self.contact_response.currents(
            1j * omega, solution[:self.rhs.size].reshape(core.n_cells, core.components), poisson)
        held, gates = core.gate_cells, len(core.gate_names)
        reactions = (np.bincount(core.gate_index[held], poisson[held].real, gates)
                     + 1j * np.bincount(core.gate_index[held], poisson[held].imag, gates))
        return (np.concatenate([contacts, 1j * omega * ELEMENTARY_CHARGE * core.scale * reactions]),
                np.concatenate([errors, np.zeros(gates)]))

    def _point(self, frequency, solution, currents, errors, circuit=None, noise=None):
        core, contacts = self.core, len(self.core.contact_names)
        warn_small_signal(core, currents, errors, frequency)
        output_power = None if self._light_gradient is None else complex(self._light_gradient @ solution)
        solution = solution[:self.rhs.size].reshape(core.n_cells, core.components)
        currents = [complex(value) for value in currents]
        return SmallSignalPoint(float(frequency), currents[:contacts], currents[contacts:],
                                psi=solution[:, 0] * core.vt, electrons=solution[:, 1] * core.scale,
                                holes=solution[:, 2] * core.scale, circuit=circuit, output_power=output_power,
                                noise=noise, current_error=float(np.max(errors, initial=0.0)))


class SmallSignalPoint:
    """One solved frequency: complex terminal currents [A/m; A in (r, z)] per contact / gate (into the device, drawn
    half: the physics applies the mirror factor), the complex per-site amplitudes psi [V], electrons, holes
    [1/m^3], the circuit's phasors (core.circuit_mna.HarmonicResult; None without a circuit), the complex amplitude
    [W] of the light output of a laser or LED (the whole device's; None without one), the noise.NoisePoint of the
    noise terminals (None without any) and the largest error of the contact currents (terminal_currents)."""

    def __init__(self, frequency, contact_currents, gate_currents, psi, electrons, holes, circuit=None,
                 output_power=None, noise=None, current_error=0.0):
        self.frequency = frequency
        self.contact_currents = contact_currents
        self.gate_currents = gate_currents
        self.psi, self.electrons, self.holes = psi, electrons, holes
        self.circuit = circuit
        self.output_power = output_power
        self.noise = noise
        self.current_error = current_error
