"""Small-signal (AC) analysis of a converged drift-diffusion state (host numpy, complex128): the Newton Jacobian J of
the DC operating point and the carrier storage M, (J + j omega M) dx = b per frequency (exp(+j omega t)) with the AC
contact / gate voltages on the held unknowns, and the terminal currents from the reactions of the held sites
(conduction + displacement); one complex factor per frequency on the core's 'linear' sparse direct solver."""
# Equations (scaled as the Newton system): continuity rows F_n = net particle outflow + V (R - G) and the transient
# V d(n - N_D+)/dt + F_n = 0 (dopant ionisation instantaneous), so M_nn = V (1 - dN_D+ / dn) on free n rows (holes
# alike); Poisson rows are quasi-static (M = 0). Held rows stay identity rows carrying their AC values (contacts: du =
# V_ac / V_T, carriers 0; gates: du = V_ac / V_T). Terminal current out of a contact into the device: the electron /
# hole reactions -q C_s sum F_n, +q C_s sum F_p of its sites plus the displacement current j omega q C_s sum V r_psi
# (the D flux out of the held region); a gate: the displacement current alone. Kirchhoff: their sum is 0 up to
# round-off (outer faces insulating), reported as current_sum.
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE
from ...solvers.cudss_factor import release_factor
from .drift_diffusion import COMPONENTS, _PinnedPattern


class SmallSignalAnalysis:
    """Linearisation of `core` (a DriftDiffusionCore with a converged state) for AC drives contact_ac / gate_ac [V] (one
    per contact / gate, in index order); solve(frequency) -> SmallSignalPoint."""

    def __init__(self, core, contact_ac, gate_ac):
        self.core = core
        state = core._require_state()
        generation = core.converged_state()['generation'] / core.scale
        layout = core.newton_layout
        _, values = core._coupled_system(state, generation)
        if not np.all(np.isfinite(values)):
            raise ValueError(f'{core.label()}: the Jacobian of the DC state is not finite (small-signal analysis)')
        pinned = core.pinned.ravel()
        self.pattern = core._pattern(layout, COMPONENTS, pinned)
        self.jacobian = self.pattern.csr_values(values)
        # reactions of the held rows need their own (unreplaced) Jacobian rows: the same values on the unpinned pattern
        reaction = _PinnedPattern(core._site_graph(), layout, COMPONENTS, np.zeros_like(pinned))   # not cached
        self.reaction_values = np.bincount(reaction.slots, values, reaction.nnz + 1)[:reaction.nnz]
        self.reaction_rows, self.reaction_columns = reaction.slot_rows, reaction.indices
        # carrier storage on the diagonal slots of the free carrier rows
        terms = core._carrier_terms(state[:, 1], state[:, 2])
        volume = core.cell_area * core.charge_fraction
        storage = np.zeros((core.n_cells, COMPONENTS))
        storage[:, 1] = volume if terms is None or terms.d_donors_dn is None else volume * (1.0 - terms.d_donors_dn)
        storage[:, 2] = volume if terms is None or terms.d_acceptors_dp is None else volume * (1.0 - terms.d_acceptors_dp)
        storage = storage.ravel()
        storage[pinned] = 0.0
        diagonal = np.flatnonzero(self.pattern.indices == self.pattern.slot_rows)
        if diagonal.size != self.pattern.size:
            raise RuntimeError(f'{core.label()}: small-signal pattern without a diagonal entry per row')
        self.storage_slots = diagonal[storage[self.pattern.slot_rows[diagonal]] != 0.0]
        self.storage = storage[self.pattern.slot_rows[self.storage_slots]]
        # right-hand side: the AC values of the held potentials
        contact_ac = np.asarray(contact_ac, dtype=np.float64)
        gate_ac = np.asarray(gate_ac, dtype=np.float64)
        if contact_ac.size != len(core.contact_names) or gate_ac.size != len(core.gate_names):
            raise ValueError(f'{core.label()}: small-signal drive needs one AC voltage per contact and gate')
        if not np.any(contact_ac) and not np.any(gate_ac):
            raise ValueError(f'{core.label()}: no ohmic_contact or gate has an ac_voltage != 0: the small-signal '
                             'analysis has no drive (set one, or leave this physics out of StudySpec.solved_physics to '
                             'run it as a stationary background physics)')
        rhs = np.zeros((core.n_cells, COMPONENTS))
        contacts, gates = core.contact_cells, core.gate_cells
        if contact_ac.size:
            rhs[contacts, 0] = contact_ac[core.contact_index[contacts]] / core.vt
        if gate_ac.size:
            rhs[gates, 0] = gate_ac[core.gate_index[gates]] / core.vt
        self.rhs = rhs.ravel().astype(np.complex128)
        self.contact_ac, self.gate_ac = contact_ac, gate_ac
        self._factor = None
        self.factorizations = 0

    def release(self) -> None:
        """Free the kept complex factor."""
        release_factor(self._factor)   # SuperLU factors have no release: freed with the reference
        self._factor = None

    def solve(self, frequency):
        """SmallSignalPoint at `frequency` [Hz] (> 0)."""
        core = self.core
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{core.label()}: small-signal frequency must be finite and > 0 Hz, got {frequency!r}')
        omega = 2.0 * math.pi * float(frequency)
        pattern = self.pattern
        data = self.jacobian.astype(np.complex128)
        data[self.storage_slots] += 1j * omega * self.storage
        row_norm = np.add.reduceat(np.abs(data), pattern.indptr[:-1])
        row_norm = np.where(row_norm > 0.0, row_norm, 1.0)
        data /= row_norm[pattern.slot_rows]
        previous, self._factor = self._factor, None
        self._factor = core.linear_solver.factorize_values(data, pattern.indptr, pattern.indices, real=False,
                                                           previous=previous, defer_check=False)
        self.factorizations += 1
        solution = np.asarray(self._factor.solve_host(self.rhs / row_norm), dtype=np.complex128)
        if not np.all(np.isfinite(solution)):
            raise ValueError(f'{core.label()}: the small-signal solve at {frequency:.6g} Hz is not finite')
        reaction = self._reactions(solution).reshape(core.n_cells, COMPONENTS)
        return self._point(frequency, omega, solution.reshape(core.n_cells, COMPONENTS), reaction)

    def _reactions(self, solution):
        """J x per row of the unpinned Jacobian (complex)."""
        products = self.reaction_values * solution[self.reaction_columns]
        size = self.rhs.size
        return (np.bincount(self.reaction_rows, products.real, size)
                + 1j * np.bincount(self.reaction_rows, products.imag, size))

    def _point(self, frequency, omega, solution, reaction):
        core = self.core
        charge = ELEMENTARY_CHARGE * core.scale
        area = core.cell_area
        contact_currents, gate_currents = [], []
        for index in range(len(core.contact_names)):
            member = core.contact_cells & (core.contact_index == index)
            conduction = charge * (-np.sum(reaction[member, 1]) + np.sum(reaction[member, 2]))
            displacement = 1j * omega * charge * np.sum(area[member] * reaction[member, 0])
            contact_currents.append(complex(conduction + displacement))
        for index in range(len(core.gate_names)):
            member = core.gate_cells & (core.gate_index == index)
            gate_currents.append(complex(1j * omega * charge * np.sum(area[member] * reaction[member, 0])))
        return SmallSignalPoint(float(frequency), contact_currents, gate_currents,
                                psi=solution[:, 0] * core.vt, electrons=solution[:, 1] * core.scale,
                                holes=solution[:, 2] * core.scale)


class SmallSignalPoint:
    """One solved frequency: complex terminal currents [A/m; A in (r, z)] per contact / gate (into the device, drawn
    half: the physics applies the mirror factor) and the complex per-site amplitudes psi [V], electrons, holes
    [1/m^3]."""

    def __init__(self, frequency, contact_currents, gate_currents, psi, electrons, holes):
        self.frequency = frequency
        self.contact_currents = contact_currents
        self.gate_currents = gate_currents
        self.psi, self.electrons, self.holes = psi, electrons, holes
