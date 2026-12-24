"""Vibrations of the line types beam and frame: the stiffness K + K_sigma of the static axial forces (setting
prestressed_modes), refused at and past the buckling load, and the time-harmonic response of the frequency_response
study."""
# K_sigma = sum N_e K_G1,e with N_e the axial force at the element middle of the linear static state (tension > 0), the
# matrix linear_buckling uses: a pinned column under N has omega_n = omega_0n sqrt(1 + N / (n^2 N_cr)). The pivot signs
# of the LDL^T of the free block count the negative stiffnesses (Sylvester): with one the straight state is unstable and
# omega^2 < 0, so no vibration about it exists.
# Frequency response, exp(+j omega t): (K + j (K_eta + omega C) - omega^2 M) u = f on the free dofs. K_eta = sum eta_e
# K_e with the material's mechanical_loss_factor eta (elastic stiffness of the elements; springs and K_sigma store
# without loss), C = alpha M + beta K the Rayleigh damping, f every mechanical load at t = 0 as an amplitude of phase 0.
# A temperature change is static: it never drives, but with prestressed_modes its axial forces give K_sigma (the
# mechanical loads are the drive, so they do not). Shown: Re u with the forces Re((1 + j eta) K_e u) - f_e of the
# element's elastic and structural-loss part (without the Rayleigh part, as in the time steps), so K_e acts on
# Re u - eta Im u; between the nodes the load bubble is divided by 1 + j eta.
import math
from dataclasses import dataclass

import numpy as np

from ...core.harmonic_probe import HarmonicProbeRecord
from ...fem.line_fem import _equilibration, _scaled, pattern_sum, restrict


@dataclass(frozen=True, eq=False)
class ResponseMatrices:
    """One sweep's CSR matrices over every dof: K (+ K_sigma), K_eta (None: no loss), C (None: undamped), M, the drive
    amplitude (n_dofs,) and its element loads."""
    stiffness: object
    loss: object
    damping: object
    mass: object
    loads: np.ndarray
    element_loads: object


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


class LineFrequencyResponse:
    """FrequencyResponseSolver part of BeamPhysics and FramePhysics (module header). The solver gives _external,
    _prestressed_stiffness, _global, element_stiffness, element_loss_factors(), _check_density(what), _show(...,
    imaginary, frequency), supports, harmonic_support_forces(support), probe_phasors(location, components) and
    _solve_response(omega, loads) -> complex (u, A u) over every dof on the matrices self._response."""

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
        """Assemble, take the drive (every mechanical load at t = 0) and clear the records of an earlier sweep."""
        if self._dirty:
            self._assemble()
        self._check_density('a frequency response')
        loads, element_loads = self._external(0.0, thermal=False)
        if not np.any(loads):
            raise ValueError(f'{self._label()}: no load drives the frequency response: every mechanical load is 0 at t '
                             '= 0 (loads are amplitudes there, a temperature change does not drive)')
        loss = self.element_loss_factors()
        if not np.all(np.isfinite(loss) & (loss >= 0.0)):
            raise ValueError(f'{self._label()}: mechanical_loss_factor must be finite and >= 0')
        stiffness = self._prestressed_stiffness(mechanical=False) if self.prestressed_modes else self.stiffness
        self._response = ResponseMatrices(
            stiffness, self._global(loss[:, None, None] * self.element_stiffness) if np.any(loss) else None,
            self.damping, self.mass, loads, element_loads)
        for record, _ in self.frequency_probes:
            record.clear()
        self._reactions = {}

    def solve_frequency_response(self, frequency) -> None:
        """One driven solve at frequency [Hz]: records of the frequency probes and support forces, fields shown."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self._label()}: a frequency response needs a frequency > 0 Hz, got {frequency!r}')
        response = self._response
        displacement, product = self._solve_response(2.0 * math.pi * frequency, response.loads)
        if not np.all(np.isfinite(displacement)):
            raise ValueError(f'{self._label()}: no finite response at {frequency:.6g} Hz: an undamped resonance; add '
                             'damping (mechanical_loss_factor, Rayleigh) or move the frequency')
        self.n_frequency_solves += 1
        self._solved = True
        self.selected_resonance = self.selected_buckling_mode = None
        self._harmonic_u, self._harmonic_reaction = displacement, product - response.loads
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
