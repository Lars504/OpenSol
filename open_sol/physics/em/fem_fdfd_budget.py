"""Loss budget of the resonances and power balance of the driven solves of em_fdfd_ez / em_fdfd_hz on triangles, from
element integrals of the assembled forms (fem_fdfd). Host numpy."""
# K_e = int_e conj(grad u) . T grad u, M_e = int_e m |u|^2 with the assembly's coefficients (at the target omega_t, PML
# stretch included) and quadrature, summed over the window elements (w) and the PML ring (r). The restricted equation
# tested with u itself (it meets the walls and the Bloch phases) is u^H K u - k^2 u^H M u = u^H b, so with
#   T_out = K_r - k^2 M_r                       (what the ring takes: the power that leaves the window)
# a resonance (b = 0) obeys   Im(k^2) Re(M_w) = Im(K_w) - Re(k^2) Im(M_w) + Im(T_out),
# Im(k^2) = 2 Re omega Im omega / C0^2, i.e. kappa = 2 Im omega = kappa_operator + kappa_mass + kappa_out with
# scale = C0^2 / (Re omega Re M_w) (the terms of resonance_budget; ez: M = eps, K = 1 / mu;
# hz: M = mu, K = eps_t / det eps_t). Every term is integrated, so the residual measures the eigenpair
# (~ vector error x 2 Q); nothing is the rest of another term.
# A driven solve (k real) obeys   Im(u^H b) = Im(K_w) - k^2 Im(M_w) + Im(T_out);  times 1 / (2 omega X0), X0 = mu0 (ez)
# or eps0 (hz), these are the source, the absorbed, the magnetic and the outgoing power [W/m].
import math

import numpy as np

from ...core.constants import C0, EPS0, MU0
from ...fem.assembly import CHUNK_ELEMENTS
from ...fem.elements import element_geometry
from ...fem.indicators import lagrange_at
from ...fem.quadrature import triangle_rule
from .fdfd_power_balance import CHECK
from .fem_fdfd import FEM_FDFD_DEGREE, _coefficients
from .resonance_budget import budget_dict


def element_forms(system, coefficients, wanted=None) -> tuple:
    """Complex128 (n_elements,) K_e and M_e (module header) of full dof coefficients; 0 on PEC elements and outside the
    bool per-element mask `wanted` (None = every element)."""
    layout = system.layout
    mesh, dofs = layout.mesh, layout.dofs
    stiffness_coefficient, mass_coefficient = _coefficients(layout, system.materials, system.omega)
    rule = triangle_rule(FEM_FDFD_DEGREE)
    stiffness, mass = (np.zeros(mesh.n_elements, dtype=np.complex128) for _ in range(2))
    solved = dofs.elements if wanted is None else dofs.elements[wanted[dofs.elements]]
    for start in range(0, len(solved), CHUNK_ELEMENTS):
        elements = solved[start:start + CHUNK_ELEMENTS]
        reference = np.broadcast_to(rule.points, (len(elements),) + rule.points.shape)
        geometry = element_geometry(mesh, elements, reference, dofs.geometry_order)
        weights = rule.weights * np.abs(geometry.determinant)
        values, gradients = lagrange_at(dofs, coefficients, elements, reference)
        tensor = stiffness_coefficient(geometry.points, elements)
        along_x, along_y = gradients[..., 0], gradients[..., 1]
        density = (tensor[..., 0, 0] * np.abs(along_x) ** 2 + tensor[..., 1, 1] * np.abs(along_y) ** 2
                   + 2.0 * tensor[..., 0, 1] * np.real(np.conj(along_x) * along_y))   # T symmetric
        stiffness[elements] = np.sum(weights * density, axis=1)
        mass[elements] = np.sum(weights * mass_coefficient(geometry.points, elements) * np.abs(values) ** 2, axis=1)
    return stiffness, mass


def form_budget(system, coefficients, omega, number, region_labels=None, region_names=()) -> dict:
    """resonance_budget.pencil_budget dict (same keys) of resonance `number` of complex omega [rad/s] solved on
    `system` (at the target), from its full dof coefficients; region_labels int (n_elements,) into region_names: the
    absorption per region. ValueError without a positive stored energy."""
    stiffness, mass = element_forms(system, coefficients)
    window = system.layout.mesh.pml_faces == 0
    k_squared = (complex(omega) / C0) ** 2
    energy = complex(mass[window].sum())
    if not energy.real > 0.0:
        raise ValueError(f'loss budget of resonance {number}: the energy weight {energy.real:.6g} of the window is not '
                         'positive (negative-permittivity or gain material dominating the mode): no decay-rate budget')
    scale = C0 ** 2 / (complex(omega).real * energy.real)
    outside = ~window
    regions = {}
    if region_labels is not None:
        rates = scale * (stiffness.imag - k_squared.real * mass.imag)
        sums = np.bincount(np.asarray(region_labels)[window], weights=rates[window], minlength=len(region_names))
        regions = {name: float(value) for name, value in zip(region_names, sums)}
    return budget_dict(complex(omega), system.omega, number, kappa_mass=-scale * k_squared.real * energy.imag,
                       kappa_operator=scale * float(stiffness[window].imag.sum()),
                       kappa_out=scale * float((stiffness[outside] - k_squared * mass[outside]).imag.sum()),
                       kappa_regions=regions, energy_weight=energy.real,
                       energy_constant=0.5 * (EPS0 if system.layout.polarization == 'ez' else MU0))


def driven_power_balance(system, free_values, load, coefficients) -> dict:
    """conservation record 'em_power_balance' (terms [W/m] of fdfd_power_balance) of one driven solve: the unknowns
    free_values of the reduced load, coefficients their full dof values."""
    ez = system.layout.polarization == 'ez'
    omega = system.omega
    scale = 1.0 / (2.0 * omega * (MU0 if ez else EPS0))
    k_squared = (omega / C0) ** 2
    window = system.layout.mesh.pml_faces == 0
    materials = system.materials   # a lossless window element (real K_e, M_e) has no term
    lossy = (materials.eps.imag != 0.0).reshape(len(window), -1).any(axis=1) | (materials.mu.imag != 0.0)
    stiffness, mass = element_forms(system, coefficients, lossy | ~window)
    source_parts = scale * (np.conj(free_values) * load).imag
    from_stiffness, from_mass = scale * stiffness[window].imag, -scale * k_squared * mass[window].imag
    out = scale * float((stiffness[~window] - k_squared * mass[~window]).imag.sum())
    absorbed, magnetic = (from_mass, from_stiffness) if ez else (from_stiffness, from_mass)
    source = float(source_parts.sum())
    gross = float(sum(np.abs(part).sum() for part in (source_parts, absorbed, magnetic))) + abs(out)
    wavelength = 2.0 * math.pi * C0 / omega
    if gross == 0.0:
        return {'check': CHECK, 'skipped': f'no power in the solve at wavelength {wavelength:.6g} m'}
    absorbed, magnetic = float(absorbed.sum()), float(magnetic.sum())
    imbalance = source - absorbed - magnetic - out
    return {'check': CHECK, 'residual': abs(imbalance) / gross, 'label': f'wavelength {wavelength:.6g} m',
            'terms': {'source_power': source, 'absorbed_power': absorbed, 'magnetic_loss': magnetic, 'power_out': out,
                      'imbalance': imbalance, 'gross_power': gross, 'wavelength': wavelength},
            'note': 'W/m (2D); power_out = power taken by the absorbing layers; gross_power = sum of the magnitudes of '
                    'every contribution'}
