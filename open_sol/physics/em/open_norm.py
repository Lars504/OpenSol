"""The open-cavity (unconjugated) norm x^T M x of a solved optical resonance and when it does not exist (host numpy);
the derivation is in the header of physics/mechanics/optomechanics_open.py."""
import math

import numpy as np

from ...core.constants import EPS0

DEGENERATE_RELATIVE = 1e-6      # |omega_a / omega_b - 1| below which two resonances of one solve count as degenerate
RIGIDITY_FLOOR = 1e-3           # |x^T M x| / (|x|^T |M| |x|) below which the open norm counts as cancelled


class OpenNormError(ValueError):
    """The open-cavity (unconjugated) normalisation does not exist for this resonance; the text says why."""


def check_partner(solve, number, name):
    """OpenNormError when another resonance of the solve (of the same azimuthal order) has the same frequency."""
    resonance = solve.resonances[number - 1]
    omega = complex(resonance.omega)
    order = getattr(resonance, 'azimuthal_order', None)
    for other_number, other in enumerate(solve.resonances, start=1):
        if other_number == number or getattr(other, 'azimuthal_order', None) != order:
            continue
        if abs(complex(other.omega) - omega) <= DEGENERATE_RELATIVE * abs(omega):
            raise OpenNormError(f"optical resonances {number} and {other_number} of '{name}' are degenerate: the "
                                'solver returns an arbitrary mixture of the two, and the vibration may couple them '
                                '(use the symmetry planes of the model to select one)')


def guarded_norm(norm, magnitude, name, number):
    """The complex norm; OpenNormError when it cancels against the sum of its magnitudes."""
    norm, magnitude = complex(norm), float(magnitude)
    if not (magnitude > 0.0 and math.isfinite(magnitude)):
        raise ValueError(f"optical resonance {number} of '{name}' vanishes: no perturbation formula")
    if abs(norm) < RIGIDITY_FLOOR * magnitude:
        raise OpenNormError(f"the unconjugated norm of optical resonance {number} of '{name}' cancels "
                            f'({abs(norm) / magnitude:.2g} of its magnitude): a travelling wave or an exceptional '
                            'point, where first-order perturbation theory does not hold')
    return norm


def diagonal_norm(field, weights, name, number):
    products = np.asarray(weights) * np.asarray(field) ** 2
    return guarded_norm(np.sum(products), np.sum(np.abs(products)), name, number)


def sparse_norm(vector, mass, name, number):
    vector = np.asarray(vector, dtype=np.complex128)
    magnitude = np.abs(vector)
    return guarded_norm(vector @ (mass @ vector), magnitude @ (abs(mass) @ magnitude), name, number)


def nedelec_energy(optical, number) -> complex:
    """U of eq. (1) of resonance `number` of a solved em_fdfd_3d physics on tetrahedra (free unknowns, complex
    symmetric mass matrix with the absorbing shell)."""
    solve, system = optical.eigen_solve, optical.fem.system
    check_partner(solve, number, optical.name)
    if not system.symmetric:
        raise OpenNormError(f"optical physics '{optical.name}' has a Bloch phase or a gyration: the open-cavity form "
                            'needs a symmetric operator')
    return EPS0 * sparse_norm(solve.resonances[number - 1].field, system.mass, optical.name, number)
