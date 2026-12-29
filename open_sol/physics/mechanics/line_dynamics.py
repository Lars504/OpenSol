"""Vibrations of the line types beam and frame: the stiffness K + K_sigma of the static axial forces (setting
prestressed_modes), refused at and past the buckling load, and the time-harmonic response of the frequency_response
study."""
# K_sigma = sum N_e K_G1,e with N_e the axial force at the element middle of the linear static state (tension > 0), the
# matrix linear_buckling uses: a pinned column under N has omega_n = omega_0n sqrt(1 + N / (n^2 N_cr)). The pivot signs
# of the LDL^T of the free block count the negative stiffnesses (Sylvester): with one the straight state is unstable and
# omega^2 < 0, so no vibration about it exists.
# Frequency response, exp(+j omega t): (K + j (K_eta + omega C) - omega^2 M) u = f on the free dofs. K_eta = sum eta_e
# K_e with the material's mechanical_loss_factor eta (elastic stiffness of the elements; springs and K_sigma store
# without loss), C = alpha M + beta K the Rayleigh damping, f the mechanical loads at t = 0 that are not marked
# constant_load as amplitudes of phase 0. Constant loads, temperature changes and settled supports are static: they
# never drive, but with prestressed_modes the axial forces of their state give K_sigma. Shown: Re u with the forces
# Re((1 + j eta) K_e u) - f_e of the element's elastic and structural-loss part (without the Rayleigh part, as in the
# time steps), so K_e acts on Re u - eta Im u; between the nodes the load bubble is divided by 1 + j eta.
import math
from dataclasses import dataclass

import numpy as np

from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.power_balance import DrivenPowerBalance, DrivenPowerRecords
from ...fem.line_fem import _equilibration, _scaled, pattern_sum, restrict
from .frequency_response import check_response_residual, real_quadratic, resonance_text

# parts of the loads, as _external takes them: every load; the drive of a frequency response (mechanical, not constant);
# what stays static there (constant loads and temperatures)
EVERY, DRIVING, STATIC = 'every', 'driving', 'static'
PRESTRESS_SOURCES = {EVERY: 'the loads', STATIC: 'the constant loads, the temperature or the settled supports'}


def takes(part, constant) -> bool:
    """Whether a part holds a mechanical load marked (constant) or not."""
    return part == EVERY or bool(constant) == (part == STATIC)


@dataclass(frozen=True, eq=False)
class ResponseMatrices:
    """One sweep's CSR matrices over every dof: K (+ K_sigma), K_eta (None: no loss), C (None: undamped), M, the drive
    amplitude (n_dofs,), its element loads and the scale 1 / sqrt(K_ii) of the residual (translations and rotations
    differ by the element length squared)."""
    stiffness: object
    loss: object
    damping: object
    mass: object
    loads: np.ndarray
    element_loads: object
    scale: np.ndarray


def prestressed_stiffness(label, stiffness, geometric, free, sources):
    """CSR K + K_sigma over every dof; ValueError when its free block (index array free) is not positive definite.
    sources: what makes the axial forces, for the message."""
    from ...solvers.sparse_direct import superlu_counting_inertia
    total = pattern_sum([stiffness, geometric]).tocsr()
    block = restrict(total, free)
    try:
        inertia = superlu_counting_inertia(_scaled(block, _equilibration(block)))
    except RuntimeError:   # exactly singular
        inertia = None
    if inertia is None:   # a zero pivot: at the critical load to round-off
        raise ValueError(f'{label}: the static axial forces of {sources} lie at a buckling load: reduce them')
    if inertia[1]:
        raise ValueError(f'{label}: the static axial forces of {sources} exceed the buckling load ({inertia[1]} '
                         'motion(s) with a negative stiffness), so vibrations about this state do not exist: reduce '
                         'them (linear_buckling gives the critical load)')
    return total


class LineFrequencyResponse(DrivenPowerRecords):
    """FrequencyResponseSolver part of BeamPhysics and FramePhysics (module header). The solver gives _external(t,
    part), _prestressed_stiffness(part), _global, held, element_stiffness, element_loss_factors(),
    _check_density(what), _show(..., imaginary, frequency), supports, harmonic_support_forces(support),
    probe_phasors(location, components) and _solve_response(omega, loads) -> complex (u, A u) over every dof on the
    matrices self._response."""

    def _clear_response(self) -> None:
        """No probes, supports or matrices (prepare)."""
        self.frequency_probes = []       # (HarmonicProbeRecord, location of probe_phasors)
        self._shown_imaginary = self._shown_frequency = None   # Im u of the shown response, its frequency [Hz]
        self._reactions = {}             # id(support) -> (support, HarmonicProbeRecord of forces, of moments)
        self._response = None            # ResponseMatrices of the running sweep
        self.n_frequency_solves = 0

    def add_frequency_probe(self, location, components) -> HarmonicProbeRecord:
        """The complex displacement components per frequency at a location (as probe_phasors takes it)."""
        record = HarmonicProbeRecord(components, unit='m', label='Displacement')
        self.frequency_probes.append((record, location))
        return record

    def reset_frequency_response(self) -> None:
        """Assemble, take the drive (the mechanical loads at t = 0 that are not constant) and clear the records of an
        earlier sweep."""
        if self._dirty:
            self._assemble()
        self._check_density('a frequency response')
        loads, element_loads = self._external(0.0, DRIVING)
        if not np.any(loads):
            raise ValueError(f'{self._label()}: no load drives the frequency response: every mechanical load is 0 at t '
                             '= 0 or marked constant_load (loads are amplitudes there, a temperature change does not '
                             'drive)')
        loss = self.element_loss_factors()
        if not np.all(np.isfinite(loss) & (loss >= 0.0)):
            raise ValueError(f'{self._label()}: mechanical_loss_factor must be finite and >= 0')
        stiffness = self._prestressed_stiffness(STATIC) if self.prestressed_modes else self.stiffness
        self._response = ResponseMatrices(
            stiffness, self._global(loss[:, None, None] * self.element_stiffness) if np.any(loss) else None,
            self.damping, self.mass, loads, element_loads, _equilibration(stiffness))
        for record, _ in self.frequency_probes:
            record.clear()
        self._reactions = {}
        self._power_balance = DrivenPowerBalance()

    def _add_power_balance(self, response, displacement, frequency) -> None:
        """The power balance of the driven solution u: the loads' work = structural loss + damping."""
        omega = 2.0 * math.pi * frequency
        work = 0.5 * omega * np.conj(displacement) * response.loads
        lost = {} if response.loss is None else {'material': 0.5 * omega * real_quadratic(response.loss, displacement)}
        if response.damping is not None:
            lost['damping'] = 0.5 * omega * omega * real_quadratic(response.damping, displacement)
        self._power_balance.add(frequency, {'loads': work.imag.sum()}, lost, apparent=np.abs(work).sum())

    def solve_frequency_response(self, frequency) -> None:
        """One driven solve at frequency [Hz]: records of the frequency probes and support forces, fields shown."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self._label()}: a frequency response needs a frequency > 0 Hz, got {frequency!r}')
        response = self._response
        try:
            displacement, product = self._solve_response(2.0 * math.pi * frequency, response.loads)
        except RuntimeError as exc:
            if 'singular' not in str(exc):
                raise
            raise ValueError(f'{resonance_text(self._label(), frequency)} ({exc})') from None
        reaction = product - response.loads
        free = ~self.held
        check_response_residual(self._label(), frequency, (response.scale * reaction)[free],
                                (response.scale * response.loads)[free],
                                ', or use fewer elements where one vibration wave spans more than about 1000')
        self._add_power_balance(response, displacement, frequency)
        self.n_frequency_solves += 1
        self._solved = True
        self.selected_resonance = self.selected_buckling_mode = None
        self._harmonic_u, self._harmonic_reaction = displacement, reaction
        self._show(displacement.real, self.time, None, response.element_loads, displacement.imag, frequency)
        for record, location in self.frequency_probes:
            record.record(frequency, self.probe_phasors(location, record.components))
        for support in self.supports:
            forces = self.harmonic_support_forces(support)
            if id(support) not in self._reactions:
                names = [[name for name in forces if name.startswith(kind)] for kind in ('F_', 'M_')]
                self._reactions[id(support)] = (support, *(HarmonicProbeRecord(group, unit=unit) for group, unit in
                                                           zip(names, ('N', 'N*m'))))
            for record in self._reactions[id(support)][1:]:
                record.record(frequency, {name: forces[name] for name in record.components})

    @property
    def _shows_harmonic(self) -> bool:   # read by definition_common.harmonic_support_result
        return self._shown_imaginary is not None

    def harmonic_reaction_table(self, support) -> dict:
        """'table' of the complex force and moment a support exerts per solved frequency (frequency_response.
        reaction_table of the forces, then of the moments; summed over the support's nodes)."""
        from .frequency_response import reaction_table
        if id(support) not in self._reactions:
            raise ValueError(f"support '{support.name}': no frequency solved yet")
        forces, moments = (reaction_table(record, support.name) for record in self._reactions[id(support)][1:])
        return {**forces, 'columns': forces['columns'] + moments['columns'][1:],
                'units': forces['units'] + moments['units'][1:],
                'rows': [left + right[1:] for left, right in zip(forces['rows'], moments['rows'])],
                'components': forces['components'] + moments['components']}
