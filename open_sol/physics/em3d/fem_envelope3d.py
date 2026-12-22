"""BeamEnvelope3D: the unidirectional beam-envelope formulation of the driven tetrahedral Nedelec solve (em_fdfd_3d on
tetrahedra, frequency_domain, feature beam_envelope): E = A exp(-j k . x) with a constant wave vector k per frequency,
given (direction and phase index) or derived from a wave port's first mode; the envelope phase rules of boundary
terms and sources."""
# Formulation (fem.envelope3d header): the curl-curl blocks gain j (G - G^T) + C, everything else of the full-field
# system keeps its blocks (trial A e^{-j k.x}, test W e^{+j k.x}: the exponentials cancel in mass, surface-impedance and
# port products). The unknowns are the envelope's Nedelec coefficients; the physical field is A e^{-j k.x} (fields_at,
# the renderer, far fields would have to apply it). A is slowly varying when k matches the local propagation, so the
# mesh needs to resolve only the envelope (the mismatch beat 2 pi / |k_true - k| and the transverse profile), not the
# wavelength along k: a guide many wavelengths long can be meshed with a few elements along it.
# Terms with loads or wave amplitudes (ports) need a constant phase phi = k . x over the dofs they touch (k parallel to
# the port normal): the core then scales their loads by e^{+j phi0} and hands them e e^{-j phi0} (exact on that face).
# A term whose support sees a varying phase is refused (ENVELOPE_PHASE_TOLERANCE; overridden through core.model_check it
# takes the phase in the middle of that range). Monitors read the column solutions
# directly: only those whose output is phase-free (losses |E|^2: SurfaceImpedance3D) declare `envelope_safe`; lumped
# ports (V, I), far fields and the error indicator are refused. Volume sources give `envelope_moments`: a point dipole
# e^{+j k.x0} g (exact); a uniform volume current is refused (its envelope load oscillates inside the elements).
# Unidirectional only: one envelope, so a wave reflected against k varies as e^{+2 j k.x} in A and needs the full
# wavelength resolution again (the bidirectional two-envelope formulation is not built).
import math

import numpy as np

from ...core.constants import C0
from ...core.model_check import STRICT

VARYING_PHASE_CONSEQUENCE = (
    'the port takes the mean phase of its face, which is good only while k . x varies little over it: a spread of s '
    'rad puts an error of about s^2 / 24 on the amplitudes and scatters light into other modes, so the S-parameters '
    'and fields are unreliable from about 0.5 rad on')
ENVELOPE_PHASE_TOLERANCE = 1e-6   # [rad] spread of k . x over a term's support dofs (a port face normal to k: ~1e-15)
WAVE_VECTOR_SOURCES = ('direction', 'port')


class BeamEnvelope3D:
    """Wave vector source of the beam-envelope formulation (module header): 'direction' = phase_index n_k along the
    unit direction (3,) (k = n_k omega / C0 d), 'port' = Re(beta) of mode `mode` (0-based) of the wave port labelled
    `port` along that port's inward normal, at every frequency (the port is prepared before the assembly); model_check:
    the ModelCheck of term_support_phase (None: the FEMPhysics3D's)."""

    def __init__(self, source='direction', direction=(1.0, 0.0, 0.0), phase_index=1.0, port=None, mode=0,
                 label='beam_envelope', model_check=None):
        if source not in WAVE_VECTOR_SOURCES:
            raise ValueError(f"beam envelope '{label}': source must be one of {WAVE_VECTOR_SOURCES}, got {source!r}")
        self.label = str(label)
        self.model_check = model_check
        self.source = source
        direction = np.asarray(direction, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(direction))
        if source == 'direction':
            if not (math.isfinite(norm) and norm > 0.0):
                raise ValueError(f"beam envelope '{label}': the direction must be finite and nonzero, got "
                                 f'{direction.tolist()}')
            phase_index = float(phase_index)
            if not (math.isfinite(phase_index) and phase_index > 0.0):
                raise ValueError(f"beam envelope '{label}': phase_index must be finite and > 0, got {phase_index!r}")
            if port is not None:
                raise ValueError(f"beam envelope '{label}': a port is read only with source 'port'")
        elif not isinstance(port, str) or not port:
            raise ValueError(f"beam envelope '{label}': source 'port' needs the wave port label, got {port!r}")
        if isinstance(mode, bool) or not isinstance(mode, (int, np.integer)) or mode < 0:
            raise ValueError(f"beam envelope '{label}': mode must be an integer >= 0, got {mode!r}")
        self.direction = direction / norm if source == 'direction' else None
        self.phase_index = float(phase_index) if source == 'direction' else None
        self.port = port if source == 'port' else None
        self.mode = int(mode)

    def wave_vector(self, fem, omega, terms=None) -> np.ndarray:
        """(3,) float64 k [rad/m] at omega [rad/s]; 'port': the port labelled `port` among `terms` (None: the fem's
        boundary terms; a nonlinear mixing input passes its own twin terms) must be prepared at omega (fem_driven3d
        prepares every term before the assembly); ValueError for an unknown port label or an evanescent mode."""
        omega = float(omega)
        if self.source == 'direction':
            return self.phase_index * omega / C0 * self.direction
        from .fem_ports3d import WavePort3D
        ports = [term for term in (fem.boundary_terms if terms is None else terms) if term.label == self.port]
        if len(ports) != 1 or not isinstance(ports[0], WavePort3D):
            raise ValueError(f"beam envelope '{self.label}': no wave port labelled '{self.port}' (the wave vector "
                             'source port)')
        return ports[0].propagation_vector(omega, self.mode)


def term_support_phase(dof_points, wave_vector, rows, label, model_check=STRICT) -> complex:
    """e^{-j phi0} of a boundary term whose loads / low-rank vectors touch the full-numbering dofs `rows` (dof_points:
    fem.dofs.dof_points(), taken once per solve): phi = k . x at their dof points must be constant within
    ENVELOPE_PHASE_TOLERANCE (module header), else model_check.refuse (overridden: phi0 the mean over the dofs)."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        return 1.0 + 0.0j
    phases = dof_points[rows] @ np.asarray(wave_vector, dtype=np.float64)
    spread = float(phases.max() - phases.min())
    if spread > ENVELOPE_PHASE_TOLERANCE:
        model_check.refuse(f"boundary term '{label}': the beam-envelope phase k . x varies by {spread:.3g} rad over "
                           'its face; ports need the envelope wave vector along their normal (direction of the beam '
                           'envelope parallel to every port axis)', VARYING_PHASE_CONSEQUENCE,
                           key=('envelope phase', label))
    return complex(np.exp(-1j * float(phases.mean())))


def envelope_points_phase(points, wave_vector) -> np.ndarray:
    """(p,) complex128 e^{-j k . x} at points (p, 3) [m] (NaN rows stay NaN)."""
    return np.exp(-1j * (np.asarray(points, dtype=np.float64) @ np.asarray(wave_vector, dtype=np.float64)))
